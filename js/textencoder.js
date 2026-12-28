/**
 * 文本编码器：描述文本 → 128 维特征哈希向量 → int8 量化 → base64。
 *
 * 与图片编码器（lab3d-80d-v1）完全独立：两者不共享向量空间，
 * 所以文搜图只把「查询文字」和「图片描述」比对，图搜图仍只比图片向量。
 *
 * 支持部分匹配，靠三件事：
 * - 中文按「单字 + 相邻双字」切分，查询词只要是描述的子串就会共享词/二元组；
 * - 拉丁文按「词 + 词内 3-gram」切分，长词的部分片段也能命中；
 * - 打分同时看余弦（对称）与覆盖率（查询权重被命中的比例，非对称），
 *   短查询落在长描述里不会被描述长度稀释。
 *
 * 不做全局 IDF：每条描述自成一体，索引因此不会因为全库增删而整体失效。
 */

import { quantizeVector } from './encoder.js';

/** 文本编码器配置；改算法就改 id，索引会按 id 判为不兼容而要求重建 */
const TEXT_ENCODER_CONFIG = {
  version: 1,
  /** 特征哈希维度 */
  dim: 128,
  /** 中文：单字与相邻双字 */
  cjkNgram: [1, 2],
  /** 拉丁文：词内 3-gram */
  latinNgram: 3,
  /** 词长达到这个值才补 3-gram，太短的词本身已足够区分 */
  latinNgramMinLength: 4,
  /** 单字权重（双字恒为 1），压低单字带来的噪声 */
  unigramScale: 0.6,
  /** 拉丁 3-gram 权重 */
  latinNgramScale: 0.45,
  /** 次线性词频 */
  tf: 'sublinear',
  /** 有符号特征哈希 */
  hash: 'signed-fnv1a',
  /** 停用词表版本 */
  stopwords: 'mini-v1',
  /** 综合打分权重：余弦 + 覆盖率 */
  score: { cosine: 0.5, coverage: 0.5 }
};

const TEXT_DIM = TEXT_ENCODER_CONFIG.dim;
const TEXT_ENCODER_ID = 'hash-ngram-128d-v1';

/** 描述与查询文字的长度上限（字） */
const TEXT_MAX_CHARS = 512;

/** 停用词：只剔除纯功能词，避免把描述性词也过滤掉 */
const CJK_STOP_UNIGRAM = new Set([
  '的', '地', '得', '了', '着', '是', '在', '和', '与', '及', '或', '也', '就', '都', '而', '并',
  '被', '把', '让', '给', '对', '我', '你', '他', '她', '它', '们', '这', '那', '个', '些', '之',
  '为', '以', '于', '从', '到', '等', '啊', '吗', '呢', '吧', '嘛', '呀', '哦', '嗯'
]);

const CJK_STOP_BIGRAM = new Set([
  '一个', '一下', '这个', '那个', '我们', '你们', '他们', '可以', '因为', '所以', '但是', '如果',
  '已经', '还是', '就是', '不是', '没有', '什么', '怎么', '这些', '那些', '这样', '那样', '时候',
  '并且', '以及', '或者', '于是', '然后', '而且', '只是', '虽然', '然而', '不过', '其实', '一些',
  '有些', '一下', '一直', '一样'
]);

const LATIN_STOP = new Set([
  'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'with', 'and', 'or', 'but', 'is', 'are',
  'was', 'were', 'be', 'been', 'being', 'it', 'its', 'this', 'that', 'these', 'those', 'as', 'by',
  'from', 'not', 'no', 'i', 'you', 'he', 'she', 'they', 'we', 'my', 'your', 'his', 'her', 'their',
  'our', 'do', 'does', 'did', 'can', 'will', 'would', 'should', 'could', 'have', 'has', 'had',
  'if', 'then', 'than', 'so', 'such', 'there', 'here', 'which', 'who', 'what', 'when', 'where',
  'into', 'over', 'under', 'about', 'up', 'down', 'out', 'off', 'all', 'any', 'each', 'more'
]);

/* ------------------------------------------------------------------ 工具 */

/** 32 位 FNV-1a，与存储层 / 核心层同名函数一致 */
const fnv1a = (text) => {
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = (hash + ((hash << 1) + (hash << 4) + (hash << 7) + (hash << 8) + (hash << 24))) >>> 0;
  }
  return hash >>> 0;
};

const hex8 = (value) => (value >>> 0).toString(16).padStart(8, '0');

const clamp01 = (value) => Math.max(0, Math.min(1, value));

/**
 * 规范化：NFKC（全角转半角）、控制字符转空格、空白折叠、按长度截断。
 * 大小写不在这里处理，拉丁文在分词时统一转小写。
 */
const normalizeText = (input) => {
  if (input === undefined || input === null) return '';
  return String(input)
    .normalize('NFKC')
    .replace(/[\u0000-\u001f\u007f]/g, ' ')
    .replace(/[\s\u00a0]+/g, ' ')
    .trim()
    .slice(0, TEXT_MAX_CHARS);
};

/**
 * 落盘用的规范化：只压掉换行与控制字符、折叠空白和截断。
 *
 * 不做 NFKC，否则「，」「：」这类全角标点会被折成半角，
 * 用户在卡片上看到的就不再是自己写的句子了。
 * 向量化时仍会走 normalizeText，所以显示形态不影响编码结果。
 */
const normalizeDisplay = (input) => {
  if (input === undefined || input === null) return '';
  return String(input)
    .replace(/[\u0000-\u001f\u007f\u00a0]/g, ' ')
    .replace(/[ \t]+/g, ' ')
    .replace(/ ?\n ?/g, '\n')
    .trim()
    .slice(0, TEXT_MAX_CHARS);
};

/** 中文 / 日文 / 韩文字符区间，按「逐个字」切 */
const CJK_RUN = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+/g;

/** 拉丁字母与数字连续段 */
const LATIN_RUN = /[a-z0-9]+/g;

const RUN = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+|[a-z0-9]+/g;

const isCjk = (char) => /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]/.test(char);

/* ---------------------------------------------------------------- 分词 */

/** 拉丁 3-gram 加前缀，避免与真实词同槽，也让它不参与结果高亮 */
const LATIN_GRAM_PREFIX = '#';

const addTerm = (counts, term, scale) => {
  const current = counts.get(term);
  if (current) current.count += 1;
  else counts.set(term, { count: 1, scale });
};

const collectCjk = (run, counts) => {
  const chars = Array.from(run);
  for (let index = 0; index < chars.length; index += 1) {
    const char = chars[index];
    if (!CJK_STOP_UNIGRAM.has(char)) addTerm(counts, char, TEXT_ENCODER_CONFIG.unigramScale);
    if (index + 1 < chars.length) {
      const bigram = char + chars[index + 1];
      if (!CJK_STOP_BIGRAM.has(bigram)) addTerm(counts, bigram, 1);
    }
  }
};

const collectLatin = (run, counts) => {
  if (!LATIN_STOP.has(run)) addTerm(counts, run, 1);
  const size = TEXT_ENCODER_CONFIG.latinNgram;
  if (run.length < TEXT_ENCODER_CONFIG.latinNgramMinLength) return;
  for (let index = 0; index + size <= run.length; index += 1) {
    addTerm(counts, `${LATIN_GRAM_PREFIX}${run.slice(index, index + size)}`, TEXT_ENCODER_CONFIG.latinNgramScale);
  }
};

/**
 * 分词并给出每个词的权重（次线性词频）。
 *
 * @param {string} input 已规范化的文本
 * @returns {Array<{term: string, weight: number}>}
 */
const termsOf = (input) => {
  const normalized = normalizeText(input);
  if (!normalized) return [];
  const lower = normalized.toLowerCase();
  const counts = new Map();

  for (const match of lower.matchAll(RUN)) {
    const run = match[0];
    if (isCjk(run[0])) collectCjk(run, counts);
    else collectLatin(run, counts);
  }

  const terms = [];
  for (const [term, record] of counts) {
    terms.push({ term, weight: record.scale * (1 + Math.log(record.count)) });
  }
  terms.sort((left, right) => (left.term < right.term ? -1 : left.term > right.term ? 1 : 0));
  return terms;
};

/* ---------------------------------------------------------------- 向量 */

const vectorOf = (terms) => {
  const vector = new Float32Array(TEXT_DIM);
  for (const { term, weight } of terms) {
    const slot = fnv1a(term) % TEXT_DIM;
    const sign = (fnv1a(`\u0002${term}`) & 1) === 0 ? 1 : -1;
    vector[slot] += sign * weight;
  }
  return vector;
};

const normOf = (vector) => {
  let sum = 0;
  for (let index = 0; index < vector.length; index += 1) sum += vector[index] * vector[index];
  return Math.sqrt(sum);
};

/**
 * 文本 → 可入库的编码结果。
 *
 * 返回值里 `norm` 是量化前的原始长度，检索时用来算「查询覆盖率」，
 * 因此索引条目必须把它一起存下来；向量本身是 L2 单位向量。
 *
 * @param {string} input 原始文本
 */
const encodeText = (input) => {
  const normalized = normalizeText(input);
  const terms = termsOf(normalized);
  const raw = vectorOf(terms);
  const norm = normOf(raw);
  if (terms.length === 0 || norm === 0) {
    return {
      empty: true,
      normalized,
      terms,
      unique: 0,
      norm: 0,
      dim: TEXT_DIM,
      vector: raw,
      base64: quantizeVector(raw)
    };
  }
  const unit = new Float32Array(TEXT_DIM);
  for (let index = 0; index < TEXT_DIM; index += 1) unit[index] = raw[index] / norm;
  return {
    empty: false,
    normalized,
    terms,
    unique: terms.length,
    norm,
    dim: TEXT_DIM,
    vector: unit,
    base64: quantizeVector(unit)
  };
};

/** 文本签名：只跟编码器与文本有关，改文件名 / 换图片内容都不会让它失效 */
const textSignature = (input) => {
  const normalized = normalizeText(input);
  if (!normalized) return `${TEXT_ENCODER_ID}#empty#0`;
  return `${TEXT_ENCODER_ID}#${hex8(fnv1a(normalized))}#${normalized.length}`;
};

/**
 * 综合打分：余弦 + 查询覆盖率。
 *
 * 两边都是单位向量时，原始点积 = cos × |q| × |d|，
 * 覆盖率 = 原始点积 / |q|² = cos × |d| / |q|，
 * 即「查询里有多少权重在描述里出现了」，短查询落在长描述里仍能拿满分。
 *
 * @param {{cos: number, queryNorm: number, docNorm: number}} [options]
 */
const scoreTextPair = ({ cos, queryNorm, docNorm }) => {
  const coverage = queryNorm > 0 && docNorm > 0 ? clamp01((cos * docNorm) / queryNorm) : 0;
  const score =
    TEXT_ENCODER_CONFIG.score.cosine * cos + TEXT_ENCODER_CONFIG.score.coverage * coverage;
  return { coverage, score };
};

/**
 * 从查询词里挑出在描述文本中出现的那些，供结果高亮。
 *
 * 只保留长度 ≥ 2 的词，拉丁 3-gram 不参与高亮（它们带 `#` 前缀）。
 *
 * @param {Array<{term: string, weight: number}>} queryTerms
 * @param {string} description 图片描述原文
 */
const matchedTerms = (queryTerms, description) => {
  const haystack = normalizeText(description).toLowerCase();
  if (!haystack) return [];
  const found = new Set();
  for (const { term } of queryTerms) {
    if (term.length < 2) continue;
    if (term.startsWith(LATIN_GRAM_PREFIX)) continue;
    if (haystack.includes(term)) found.add(term);
  }
  return [...found].sort((left, right) => right.length - left.length || left.localeCompare(right)).slice(0, 12);
};

export {
  TEXT_ENCODER_CONFIG,
  TEXT_ENCODER_ID,
  TEXT_DIM,
  TEXT_MAX_CHARS,
  normalizeText,
  normalizeDisplay,
  termsOf,
  encodeText,
  textSignature,
  scoreTextPair,
  matchedTerms
};
