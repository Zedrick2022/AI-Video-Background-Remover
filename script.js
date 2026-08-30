import {
    ImageSegmenter,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/+esm";

const video = document.querySelector("#sourceVideo");
const bgVideo = document.querySelector("#backgroundVideo");
const bgImage = document.querySelector("#backgroundImage");
const overlayImage = document.querySelector("#overlayImage");
const canvas = document.querySelector("#outputCanvas");
const ctx = canvas.getContext("2d", { willReadFrequently: true });

const subjectCanvas = document.createElement("canvas");
const subjectCtx = subjectCanvas.getContext("2d", { willReadFrequently: true });

const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });

const previousMaskCanvas = document.createElement("canvas");
const previousMaskCtx = previousMaskCanvas.getContext("2d");

const manualEraseCanvas = document.createElement("canvas");
const manualEraseCtx = manualEraseCanvas.getContext("2d");

const manualRestoreCanvas = document.createElement("canvas");
const manualRestoreCtx = manualRestoreCanvas.getContext("2d");

const state = {
    aiEnabled: false,
    beforeMode: false,
    brushMode: "erase",
    feather: 4,
    hair: 55,
    temporal: 70,
    brightness: 100,
    contrast: 100,
    saturation: 100,
    warmth: 0,
    shadow: 10,
    glow: 0,
    glowColor: "#55ccff",
    backgroundMode: "transparent",
    backgroundColor: "#111827",
    backgroundBlur: 15,
    scale: 100,
    x: 0,
    y: 0,
    rotation: 0,
    flipX: false,
    flipY: false,
    text: "",
    textSize: 48,
    textColor: "#ffffff",
    textX: 50,
    textY: 15,
    overlaySize: 20,
    overlayX: 85,
    overlayY: 85,
    trimStart: 0,
    trimEnd: 0
};

let segmenter = null;
let videoReady = false;
let previousVideoTime = -1;
let drawing = false;
let history = [];
let historyIndex = -1;
let lastObjectUrls = [];

document.querySelector("#videoUpload").addEventListener("change", event => {
    const file = event.target.files[0];
    if (!file) return;

    if (!file.type.startsWith("video/")) {
        alert("Please select a video file.");
        return;
    }

    const url = URL.createObjectURL(file);
    lastObjectUrls.push(url);
    video.src = url;

    document.querySelector("#fileInfo").textContent =
        `${file.name} • ${formatBytes(file.size)}`;

    video.onloadedmetadata = () => {
        videoReady = true;
        configureCanvas();

        state.trimStart = 0;
        state.trimEnd = video.duration;

        document.querySelector("#trimStart").value = 0;
        document.querySelector("#trimEnd").value = video.duration.toFixed(2);
        document.querySelector("#duration").textContent = formatTime(video.duration);
        document.querySelector("#status").textContent = "Video ready";

        saveHistory();
        renderLoop();
    };
});

function configureCanvas() {
    const ratio = document.querySelector("#aspectRatio").value;

    let width = video.videoWidth || 1280;
    let height = video.videoHeight || 720;

    const maxDimension = 1280;
    const shrink = Math.min(1, maxDimension / Math.max(width, height));

    width *= shrink;
    height *= shrink;

    if (ratio === "16:9") {
        width = 1280;
        height = 720;
    } else if (ratio === "9:16") {
        width = 720;
        height = 1280;
    } else if (ratio === "1:1") {
        width = 1080;
        height = 1080;
    } else if (ratio === "4:5") {
        width = 864;
        height = 1080;
    }

    canvas.width = Math.round(width);
    canvas.height = Math.round(height);

    [
        subjectCanvas,
        maskCanvas,
        previousMaskCanvas,
        manualEraseCanvas,
        manualRestoreCanvas
    ].forEach(c => {
        c.width = canvas.width;
        c.height = canvas.height;
    });

    manualEraseCtx.clearRect(0, 0, canvas.width, canvas.height);
    manualRestoreCtx.clearRect(0, 0, canvas.width, canvas.height);
}

async function loadSegmenter() {
    if (segmenter) return;

    showLoading(true);

    try {
        const vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );

        segmenter = await ImageSegmenter.createFromOptions(
            vision,
            {
                baseOptions: {
                    modelAssetPath:
                    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
                    delegate: "GPU"
                },
                runningMode: "VIDEO",
                outputCategoryMask: true,
                outputConfidenceMasks: true
            }
        );

        document.querySelector("#status").textContent = "AI segmentation ready";
    } catch (error) {
        console.error(error);
        alert("The AI segmentation model could not load. Try Chrome/Edge and make sure you are online.");
    } finally {
        showLoading(false);
    }
}

document.querySelector("#removeBackgroundBtn").addEventListener("click", async () => {
    if (!videoReady) {
        alert("Upload a video first.");
        return;
    }

    await loadSegmenter();

    if (!segmenter) return;

    state.aiEnabled = true;
    state.backgroundMode = document.querySelector("#backgroundMode").value;

    document.querySelector("#status").textContent = "AI background removal active";
    saveHistory();
});

async function renderLoop() {
    if (!videoReady) return;

    try {
        await renderFrame();
    } catch (error) {
        console.error("Frame render error:", error);
    }

    updatePlaybackUI();
    requestAnimationFrame(renderLoop);
}

async function renderFrame() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (state.beforeMode || !state.aiEnabled) {
        drawVideoCover(ctx, video, canvas.width, canvas.height);
        drawOverlays();
        return;
    }

    await createSubjectMask();
    drawBackground();
    drawSubject();
    drawOverlays();
}

async function createSubjectMask() {
    if (!segmenter || video.readyState < 2) return;

    if (previousVideoTime === video.currentTime) return;
    previousVideoTime = video.currentTime;

    const timestamp = performance.now();
    const result = segmenter.segmentForVideo(video, timestamp);

    if (!result.confidenceMasks || !result.confidenceMasks.length) return;

    const mask = result.confidenceMasks[0];
    const data = mask.getAsFloat32Array();
    const maskWidth = mask.width;
    const maskHeight = mask.height;

    const temp = document.createElement("canvas");
    temp.width = maskWidth;
    temp.height = maskHeight;

    const tempCtx = temp.getContext("2d");
    const imageData = tempCtx.createImageData(maskWidth, maskHeight);

    for (let i = 0; i < data.length; i++) {
        let probability = data[i];
        const softness = state.hair / 100;

        probability = smoothstep(
            0.25 - softness * .12,
            0.75 + softness * .12,
            probability
        );

        const alpha = Math.round(probability * 255);
        const index = i * 4;

        imageData.data[index] = 255;
        imageData.data[index + 1] = 255;
        imageData.data[index + 2] = 255;
        imageData.data[index + 3] = alpha;
    }

    tempCtx.putImageData(imageData, 0, 0);

    maskCtx.clearRect(0, 0, canvas.width, canvas.height);
    maskCtx.save();
    maskCtx.filter = `blur(${state.feather}px)`;
    maskCtx.drawImage(temp, 0, 0, canvas.width, canvas.height);
    maskCtx.restore();

    if (state.temporal > 0) {
        const amount = Math.min(0.92, state.temporal / 100);
        maskCtx.save();
        maskCtx.globalAlpha = amount;
        maskCtx.drawImage(previousMaskCanvas, 0, 0);
        maskCtx.restore();
    }

    // Manual erase removes alpha.
    maskCtx.save();
    maskCtx.globalCompositeOperation = "destination-out";
    maskCtx.drawImage(manualEraseCanvas, 0, 0);
    maskCtx.restore();

    // Manual restore adds alpha back.
    maskCtx.save();
    maskCtx.globalCompositeOperation = "source-over";
    maskCtx.drawImage(manualRestoreCanvas, 0, 0);
    maskCtx.restore();

    previousMaskCtx.clearRect(0, 0, canvas.width, canvas.height);
    previousMaskCtx.drawImage(maskCanvas, 0, 0);

    mask.close?.();
}

function drawSubject() {
    subjectCtx.clearRect(0, 0, canvas.width, canvas.height);
    subjectCtx.save();

    const centerX = canvas.width / 2 + state.x;
    const centerY = canvas.height / 2 + state.y;

    subjectCtx.translate(centerX, centerY);
    subjectCtx.rotate(state.rotation * Math.PI / 180);
    subjectCtx.scale(state.flipX ? -1 : 1, state.flipY ? -1 : 1);

    const scale = state.scale / 100;
    const width = canvas.width * scale;
    const height = canvas.height * scale;

    const sepia = Math.max(0, state.warmth) / 100;
    subjectCtx.filter = `
        brightness(${state.brightness}%)
        contrast(${state.contrast}%)
        saturate(${state.saturation}%)
        sepia(${sepia})
    `;

    drawVideoCoverCentered(subjectCtx, video, width, height);
    subjectCtx.restore();

    subjectCtx.globalCompositeOperation = "destination-in";
    subjectCtx.drawImage(maskCanvas, 0, 0);
    subjectCtx.globalCompositeOperation = "source-over";

    if (state.shadow > 0) {
        ctx.save();
        ctx.shadowColor = "rgba(0,0,0,.65)";
        ctx.shadowBlur = state.shadow;
        ctx.shadowOffsetY = state.shadow / 3;
        ctx.drawImage(subjectCanvas, 0, 0);
        ctx.restore();
    }

    if (state.glow > 0) {
        ctx.save();
        ctx.shadowColor = state.glowColor;
        ctx.shadowBlur = state.glow;
        ctx.drawImage(subjectCanvas, 0, 0);
        ctx.restore();
    }

    ctx.drawImage(subjectCanvas, 0, 0);
}

function drawBackground() {
    const mode = state.backgroundMode;

    if (mode === "transparent") return;

    if (mode === "color") {
        ctx.fillStyle = state.backgroundColor;
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        return;
    }

    if (mode === "image" && bgImage.complete && bgImage.src) {
        drawImageCover(ctx, bgImage, canvas.width, canvas.height);
        return;
    }

    if (mode === "video" && bgVideo.readyState >= 2) {
        drawVideoCover(ctx, bgVideo, canvas.width, canvas.height);
        return;
    }

    if (mode === "blur") {
        ctx.save();
        ctx.filter = `blur(${state.backgroundBlur}px)`;
        ctx.translate(canvas.width / 2, canvas.height / 2);
        ctx.scale(1.1, 1.1);
        ctx.translate(-canvas.width / 2, -canvas.height / 2);
        drawVideoCover(ctx, video, canvas.width, canvas.height);
        ctx.restore();
    }
}

document.querySelector("#backgroundImageUpload").addEventListener("change", event => {
    const file = event.target.files[0];
    if (!file) return;

    bgImage.src = URL.createObjectURL(file);
    lastObjectUrls.push(bgImage.src);

    bgImage.onload = () => {
        state.backgroundMode = "image";
        document.querySelector("#backgroundMode").value = "image";
        saveHistory();
    };
});

document.querySelector("#backgroundVideoUpload").addEventListener("change", event => {
    const file = event.target.files[0];
    if (!file) return;

    bgVideo.src = URL.createObjectURL(file);
    lastObjectUrls.push(bgVideo.src);

    bgVideo.onloadeddata = () => {
        state.backgroundMode = "video";
        document.querySelector("#backgroundMode").value = "video";
        bgVideo.currentTime = 0;
        bgVideo.play().catch(() => {});
        saveHistory();
    };
});

document.querySelector("#backgroundMode").addEventListener("change", event => {
    state.backgroundMode = event.target.value;
    saveHistory();
});

document.querySelector("#backgroundColor").addEventListener("input", event => {
    state.backgroundColor = event.target.value;
    state.backgroundMode = "color";
    document.querySelector("#backgroundMode").value = "color";
});

document.querySelector("#backgroundBlur").addEventListener("input", event => {
    state.backgroundBlur = +event.target.value;
});

bindRange("feather", "feather");
bindRange("hairRefinement", "hair");
bindRange("temporalSmoothing", "temporal");

document.querySelector("#eraseBrushBtn").onclick = () => state.brushMode = "erase";
document.querySelector("#restoreBrushBtn").onclick = () => state.brushMode = "restore";

canvas.addEventListener("pointerdown", event => {
    if (!state.aiEnabled) return;

    drawing = true;
    canvas.setPointerCapture(event.pointerId);
    paintMask(event);
});

canvas.addEventListener("pointermove", event => {
    if (!drawing) return;
    paintMask(event);
});

canvas.addEventListener("pointerup", () => {
    drawing = false;
    saveHistory();
});

function paintMask(event) {
    const rect = canvas.getBoundingClientRect();

    const x = (event.clientX - rect.left) * canvas.width / rect.width;
    const y = (event.clientY - rect.top) * canvas.height / rect.height;
    const size = +document.querySelector("#brushSize").value;

    const targetCtx = state.brushMode === "erase" ? manualEraseCtx : manualRestoreCtx;

    targetCtx.save();
    targetCtx.beginPath();
    targetCtx.arc(x, y, size, 0, Math.PI * 2);
    targetCtx.fillStyle = "rgba(255,255,255,1)";
    targetCtx.fill();
    targetCtx.restore();
}

document.querySelector("#clearManualMask").onclick = () => {
    manualEraseCtx.clearRect(0, 0, canvas.width, canvas.height);
    manualRestoreCtx.clearRect(0, 0, canvas.width, canvas.height);
};

bindRange("brightness", "brightness");
bindRange("contrast", "contrast");
bindRange("saturation", "saturation");
bindRange("warmth", "warmth");
bindRange("shadow", "shadow");
bindRange("glow", "glow");

document.querySelector("#glowColor").addEventListener("input", event => {
    state.glowColor = event.target.value;
});

bindRange("scale", "scale");
bindRange("positionX", "x");
bindRange("positionY", "y");
bindRange("rotation", "rotation");

document.querySelector("#flipHorizontal").onclick = () => {
    state.flipX = !state.flipX;
    saveHistory();
};

document.querySelector("#flipVertical").onclick = () => {
    state.flipY = !state.flipY;
    saveHistory();
};

document.querySelector("#aspectRatio").addEventListener("change", () => {
    configureCanvas();
    saveHistory();
});

document.querySelector("#textInput").addEventListener("input", event => {
    state.text = event.target.value;
});

bindRange("textSize", "textSize");
bindRange("textX", "textX");
bindRange("textY", "textY");

document.querySelector("#textColor").addEventListener("input", event => {
    state.textColor = event.target.value;
});

document.querySelector("#overlayUpload").addEventListener("change", event => {
    const file = event.target.files[0];
    if (!file) return;

    overlayImage.src = URL.createObjectURL(file);
    lastObjectUrls.push(overlayImage.src);
    overlayImage.onload = saveHistory;
});

bindRange("overlaySize", "overlaySize");
bindRange("overlayX", "overlayX");
bindRange("overlayY", "overlayY");

function drawOverlays() {
    if (state.text) {
        ctx.save();
        ctx.fillStyle = state.textColor;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.font = `700 ${state.textSize}px Arial`;
        ctx.shadowColor = "rgba(0,0,0,.55)";
        ctx.shadowBlur = 8;

        ctx.fillText(
            state.text,
            canvas.width * state.textX / 100,
            canvas.height * state.textY / 100
        );

        ctx.restore();
    }

    if (overlayImage.complete && overlayImage.src) {
        const width = canvas.width * state.overlaySize / 100;
        const ratio = overlayImage.naturalHeight / overlayImage.naturalWidth || 1;
        const height = width * ratio;

        ctx.drawImage(
            overlayImage,
            canvas.width * state.overlayX / 100 - width / 2,
            canvas.height * state.overlayY / 100 - height / 2,
            width,
            height
        );
    }
}

document.querySelector("#playBtn").onclick = async () => {
    if (!videoReady) return;

    if (video.paused) {
        await video.play();
        if (state.backgroundMode === "video") {
            bgVideo.play().catch(() => {});
        }
    } else {
        video.pause();
        bgVideo.pause();
    }
};

video.addEventListener("play", () => {
    document.querySelector("#playBtn").textContent = "⏸";
});

video.addEventListener("pause", () => {
    document.querySelector("#playBtn").textContent = "▶";
});

document.querySelector("#muteBtn").onclick = () => {
    video.muted = !video.muted;

    document.querySelector("#muteBtn").textContent =
        video.muted ? "🔇" : "🔊";
};

document.querySelector("#seekBar").addEventListener("input", event => {
    if (!video.duration) return;

    video.currentTime = video.duration * event.target.value / 100;

    if (bgVideo.src && Number.isFinite(bgVideo.duration) && bgVideo.duration > 0) {
        bgVideo.currentTime = video.currentTime % bgVideo.duration;
    }
});

function updatePlaybackUI() {
    if (!videoReady) return;

    document.querySelector("#currentTime").textContent = formatTime(video.currentTime);

    document.querySelector("#seekBar").value =
        video.duration ? video.currentTime / video.duration * 100 : 0;

    if (!video.paused && video.currentTime >= state.trimEnd) {
        video.pause();
        bgVideo.pause();
    }
}

document.querySelector("#trimStart").addEventListener("change", event => {
    state.trimStart = Math.max(0, +event.target.value);
    video.currentTime = state.trimStart;
    saveHistory();
});

document.querySelector("#trimEnd").addEventListener("change", event => {
    state.trimEnd = Math.min(video.duration, +event.target.value);
    saveHistory();
});

document.querySelector("#beforeAfterBtn").onclick = () => {
    state.beforeMode = !state.beforeMode;

    document.querySelector("#beforeAfterBtn").textContent =
        state.beforeMode ? "Showing BEFORE" : "Before / After";
};

document.querySelectorAll(".tool").forEach(button => {
    button.addEventListener("click", () => {
        document.querySelectorAll(".tool").forEach(item => item.classList.remove("active"));
        button.classList.add("active");

        document.querySelectorAll(".settings-panel").forEach(
            panel => panel.classList.remove("active")
        );

        document.getElementById(button.dataset.panel).classList.add("active");
    });
});

function saveHistory() {
    const snapshot = JSON.parse(JSON.stringify(state));

    history = history.slice(0, historyIndex + 1);
    history.push(snapshot);
    historyIndex = history.length - 1;

    if (history.length > 30) {
        history.shift();
        historyIndex--;
    }
}

document.querySelector("#undoBtn").onclick = () => {
    if (historyIndex <= 0) return;

    historyIndex--;
    Object.assign(state, history[historyIndex]);
    syncUI();
};

document.querySelector("#redoBtn").onclick = () => {
    if (historyIndex >= history.length - 1) return;

    historyIndex++;
    Object.assign(state, history[historyIndex]);
    syncUI();
};

document.querySelector("#exportBtn").addEventListener("click", exportVideo);

async function exportVideo() {
    if (!videoReady) {
        alert("Upload a video first.");
        return;
    }

    const fps = +document.querySelector("#exportFPS").value;
    const bitrate = +document.querySelector("#exportQuality").value;
    const requested = document.querySelector("#exportFormat").value;
    const mime = chooseMimeType(requested);

    if (!mime) {
        alert("Your browser does not support the requested video recording format.");
        return;
    }

    const extension = mime.includes("mp4") ? "mp4" : "webm";

    document.querySelector("#exportProgress").textContent = "Preparing export...";

    video.pause();
    bgVideo.pause();

    video.currentTime = state.trimStart;
    if (bgVideo.src) bgVideo.currentTime = 0;

    await waitForSeek(video);

   
