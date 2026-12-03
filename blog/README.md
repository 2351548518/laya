# laya-multimodal 中文发布博客

在仓库根目录执行 `python scripts/docs_site.py build`，随后运行
`python -m http.server --directory site 8000`，打开 `http://127.0.0.1:8000/blog/`。
GitHub Pages 的 Docs 工作流会发布同一目录结构。

网站使用静态 HTML、CSS 和 JavaScript。原生及 GGUF 表格按对应模型卡的评测 JSON 填写。
`assets/examples.json` 保留四组 Qwen 推理和一组 Gemma 音频样例的输入及原始响应。
`assets/hummingbird-boxes.json` 记录蜂鸟演示的素材、模型、帧率和逐帧输出。

蜂鸟素材为 Mike's Birds 的 [Hummingbird at Flower in California](https://commons.wikimedia.org/wiki/File:Hummingbird_at_Flower_in_California.webm)。
输入片段经过截取、缩放、静音和重采样，定位视频叠加了逐帧预测框。这两段视频和对应封面帧采用
[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) 许可。
咖啡照片由 Rachel Michetti 拍摄，scikit-image 以 [CC0 提供](https://scikit-image.org/docs/0.25.x/api/skimage.data.html#skimage.data.coffee)。

封面 `assets/cover.webp` 使用内置 ImageGen 生成。原始提示如下。

> Original editorial cover artwork for a Chinese open-source multimodal decision model release. Photorealistic studio still life, dark midnight navy backdrop with calm teal and lavender light. Three distinct suspended translucent media panels, a still photo of coffee on a desk, a short filmstrip showing a blue shape moving, and a delicate sound waveform, converge toward one small luminous mint decision node. Sparse, precise scientific aesthetic with lightly textured glass, fine edges, generous breathing room and one clear focal point. Landscape 16:10 composition, crisp and legible at half-page width, quiet dark edges. No text, letters, numbers, brands, logos, watermarks, people, dashboards or charts.
