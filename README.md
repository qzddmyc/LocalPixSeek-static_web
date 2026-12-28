# LocalPixSeek-static_web 以图搜图-纯前端实现

基于 [LocalPixSeek](https://github.com/qzddmyc/LocalPixSeek) 项目派生的纯前端版本。

## 启动

ESM 与 IndexedDB 在 `file://` 下不可用，需要任意静态服务器打开，例如：

```bash
# python

python -m http.server 8618 --bind 127.0.0.1
```
或
```bash
# npm

npm install -g http-server
http-server -a 127.0.0.1 -p 8618
```

然后打开 <http://127.0.0.1:8618>。

注意，当直接打开 html 文件使用、或是处于不安全访问（http / 非 localhost 环境）时，图片哈希算法会由 SHA-1 退化为 FNV-1a。

## 目录
```
.
├── index.html
├── css/styles.css
└── js/
    ├── encoder.js     图片 → 80 维向量 → int8 base64
    ├── textencoder.js 描述文本 → 128 维向量 → int8 base64
    ├── storage.js     图片库与图片 / 文本索引的存取
    ├── core.js        业务单例 pixseek：图库 / 双索引 / 图搜图 / 文搜图 / 生成图
    └── app.js         界面编排
```

## 核心逻辑

- 图片向量化在浏览器里用 Canvas 完成；存储时按内容哈希为 id，同一文件不做重复入库，索引定位使用 id 而不依赖文件名；
- 图片与索引的存取抽离在 `js/storage.js`，导出 `images` / `index` 两个 object，默认使用 IndexedDB；需要换存储后端（IPFS、远端接口等），只需重写 `storage.js` 里这两个 object 的方法，其余文件不需要修改；
- 核心逻辑封装成单例 `pixseek`，私有成员以 `_` 前缀，入参与返回值均为 object 保证可扩展。

## 文搜图

此项目在原项目的基础上，新增了文搜图功能：支持按描述文本进行部分匹配，文本向量化由 `js/textencoder.js` 实现。

### 实现原理

图片描述会单独生成文本索引，与图片视觉索引分开存储，并通过图片 id 关联。保存描述不会立即建立文本索引；点击“一键生成索引”时才创建或更新文本索引。图搜图仍只比较图片向量，文搜图也不会把文字向量与图片向量直接比较。

编码时，中文提取单字和相邻双字，英文及数字提取词语和较长词语中的三字符片段；再用特征哈希映射到 128 维向量并量化存储。查询文字使用相同的编码方式，因此描述和查询中的部分相同词语或片段也可以匹配。注意：**这里的匹配基于文字特征，而非语义理解；支持部分词语匹配，但不理解同义词**。

检索时，将查询向量与描述向量计算余弦相似度，并结合查询内容覆盖度评分后排序，最后展示对应图片。覆盖度可以减少短查询被长描述稀释的影响。
