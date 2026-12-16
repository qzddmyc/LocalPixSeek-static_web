# LocalPixSeek-static_web 以图搜图-纯前端实现

基于 [LocalPixSeek](https://github.com/qzddmyc/LocalPixSeek) 项目派生的纯前端版本。

## 启动

ESM 与 IndexedDB 在 `file://` 下不可用，需要任意静态服务器打开，例如：

> ```bash
> # python
> 
> cd static-web
> python -m http.server 8618 --bind 127.0.0.1
> ```
> 或
> ```bash
> # npm
> 
> npm install -g http-server
> cd static-web
> http-server -a 127.0.0.1 -p 8618
> ```

然后打开 <http://127.0.0.1:8618>。

注意，当直接打开 html 文件使用、或是处于不安全访问（http / 非 localhost 环境），图片哈希算法会由 SHA-1 退化为 FNV-1a。

## 目录
```
.
├── index.html
├── css/styles.css
└── js/
    ├── encoder.js     图片 → 80 维向量 → int8 base64
    ├── storage.js     图片 / 索引两个存取对象
    ├── core.js        业务单例 pixseek：图库 / 索引 / 检索 / 生成图
    └── app.js         界面编排
```

## 核心逻辑

- 图片向量化在浏览器里用 Canvas 完成；存储时按内容哈希为 id，同一文件不做重复入库，索引定位使用 id 而不依赖文件名；
- 图片与索引的存取抽离在 `js/storage.js`，导出 `images` / `index` 两个 object，默认使用 IndexedDB；需要换存储后端（IPFS、远端接口等），只需重写 `storage.js` 里这两个 object 的方法，其余文件不需要修改；
- 核心逻辑封装成单例 `pixseek`，私有成员以 `_` 前缀，入参与返回值均为 object 保证可扩展。
