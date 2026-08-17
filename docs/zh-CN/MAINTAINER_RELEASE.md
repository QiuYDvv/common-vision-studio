# 维护者发布指南

发布产物由工作流自动构建，但首次推送后仍需仓库所有者完成一次性配置。

## GitHub 设置

1. 启用 Issues、Discussions 和私密漏洞报告。
2. 在 Social preview 中上传 `docs/assets/social-preview.png`。
3. 添加 topics：`computer-vision`、`opencv`、`raspberry-pi`、`edge-ai`、
   `robotics`、`camera-calibration`、`yolo`、`gimbal`、`flask`、`python`。
4. 保护 `main`：必须通过 Pull Request、必需 CI、解决全部对话，并禁止强推和删除。
5. 启用 Dependabot alerts 与 security updates。

普通仓库设置可在 GitHub CLI 登录后执行：

```bash
gh repo edit QiuYDvv/common-vision-studio \
  --enable-issues --enable-discussions \
  --add-topic computer-vision,opencv,raspberry-pi,edge-ai,robotics,camera-calibration,yolo,gimbal,flask,python
```

## PyPI Trusted Publishing

在 PyPI 创建 `common-vision-studio` 项目或 pending publisher，授权仓库
`QiuYDvv/common-vision-studio`、工作流 `.github/workflows/release.yml` 和环境
`pypi`。GitHub 中不保存 PyPI API token。

## 发布 v1.2.0

在干净的 `main` 上完成下列检查并推送标签。工作流会重跑测试，生成 wheel、
sdist、确定性 ZIP 和 SHA-256，创建 GitHub Release，并只把 wheel/sdist 发往 PyPI。

```bash
python -m pytest -q -m "not native and not hardware"
python -m build
python -m twine check dist/*
git tag -a v1.2.0 -m "Common Vision Studio v1.2.0"
git push origin main v1.2.0
```

PyPI 版本不可覆盖。若发布后流程失败，应修复并增加补丁版本，不能替换已有产物。
