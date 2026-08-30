# AI Video Background Studio

This is a browser-based starter project for:
- Video upload
- MediaPipe person segmentation
- Background removal/replacement
- Edge feathering
- Hair refinement control
- Temporal mask smoothing
- Erase/restore mask brushes
- Background image/video/colour/blur
- Brightness/contrast/saturation/warmth
- Shadow/glow
- Scale/position/rotation/flip
- TikTok/Reels/YouTube aspect ratios
- Text overlay
- Logo/sticker overlay
- Playback and seeking
- Timeline trimming
- Before/after preview
- Undo/redo
- WebM export and MP4 when the browser supports MediaRecorder MP4

## Important

Do not open index.html directly with file:// if the AI model fails to load.

Use one of these:
1. GitHub Pages
2. VS Code Live Server
3. Python local server:
   python -m http.server 8000

Then open:
http://localhost:8000

## Browser recommendation

Chrome or Edge is recommended.

## Internet requirement

This project loads MediaPipe and the segmentation model from CDNs, so an internet connection is required unless you download and self-host those files.

## Export note

MP4 export depends on browser MediaRecorder codec support. If MP4 is unsupported, choose WebM or use the Auto option.

