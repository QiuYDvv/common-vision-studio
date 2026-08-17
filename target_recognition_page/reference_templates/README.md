# 模板资源

每个模板使用一个 JSON 清单，图片路径相对于清单文件。例如：

```json
{
  "category": "arrow_up",
  "image": "arrow_up.png",
  "threshold": 0.84,
  "scales": [0.75, 1.0, 1.25],
  "max_matches": 3
}
```

也可使用 `{ "templates": [...] }` 在一个清单中注册多个模板。运行时可通过页面“重新扫描资源”加载新增模板。
