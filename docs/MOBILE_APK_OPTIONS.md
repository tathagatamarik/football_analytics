# Video-only mobile app: options

Goal: something to show clubs before any sensor is bought. A coach films a serve, a stroke, a kick, a sprint or a
landing on a phone. The app returns joint angles, key frames, metrics against reference bands, and coaching cues
with drills.

The analysis already exists: the **Video Biomechanics Lab** page in both apps.
- Pose: YOLO pose, 17 keypoints.
- Angles: 2D joint angles.
- Movements: tennis serve and groundstroke; football kick, sprint and drop landing.
- Rules: banded rules with cues and drills.
- Demo mode: works with no video at all.

The options below differ only in how it gets onto a phone.

| Option | What the user installs | Works offline | Cost | Effort | Verdict |
|---|---|---|---|---|---|
| 1. Android WebView shell (in `mobile/android/`) | An APK that opens the hosted Video Lab page full screen, with camera / gallery upload | No, the server does the analysis | Rs 0 (GitHub Actions builds it) | Done, needs the hosted URL | **Use now for club demos** |
| 2. Web app "Add to Home screen" | Nothing (bookmark icon) | No | Rs 0 | None | Use for iPhone users |
| 3. Flutter app with on-device pose (Google ML Kit Pose or MediaPipe Pose Landmarker) | A real app, Android and iOS | Yes | Rs 0 tools; Play Store account USD 25 once; Apple USD 99 a year | 4-6 weeks for one developer | **Build after the first club says yes** |
| 4. Native Kotlin + MediaPipe Tasks | Android app | Yes | As option 3 | 6-8 weeks, Android only | Only if iOS is not needed |
| 5. Python on the phone (Kivy / BeeWare) | APK | Partly | Rs 0 | High, and the pose stack does not port well | Not recommended |

## Option 1: build the APK today
1. Deploy the app (share.streamlit.io, or a free Hugging Face Space for more RAM and CPU). Note the URL, for example `https://<your-app>.streamlit.app`.
2. On GitHub, go to **Actions**, then **Android Video Lab APK**, then **Run workflow**. Paste `https://<your-app>.streamlit.app/?mode=mobile`.
3. After about 5 minutes, download `video-lab-apk` from the run and install `app-debug.apk` on the phone. Allow "install unknown apps" for this one install.

What it does:
- Opens the page without the Streamlit menu (`?mode=mobile&embed=true`: only the Video Lab, no sidebar).
- The upload button offers "record with camera" (15 s limit) or "choose from gallery".
- Back navigates inside the page, and an offline screen appears when there is no network.

Limits:
- The free Streamlit server sleeps when idle, so the first open can take up to a minute.
- Pose on a shared CPU runs at a few frames per second, so a 10 s clip takes about 1-2 minutes. Trim clips to one repetition.

## Option 3: the "real app" path
- Pose: ML Kit Pose Detection (33 landmarks, on-device, free) or the MediaPipe Pose Landmarker.
- Port the rules: copy `video_biomech/kinematics.py`, `findings.py` and `analysis.py` to Dart. They are small and have no ML in them.
- Storage: results go to local storage first, then an optional sync to the club dashboard.
- Extras that sell well to coaches:
  - side-by-side comparison with the player's best clip
  - slow-motion scrubbing with the skeleton drawn on
  - a PDF summary for parents or academy staff

## Honesty rules that carry over to every option
- All angles are 2D estimates from one camera. Camera position changes them, and each movement page says where to stand.
- Reference bands are approximate coaching ranges. Edit them per squad in `video_biomech/analysis.py`.
- Results are coaching prompts, not a medical assessment.

## Update 13 Dec 2026: native on-device app (recommended)

A separate native Android project (`sports_cv_app`, Football and Tennis flavours) now runs the analysis on the phone with MediaPipe pose. It needs no server and no internet. Upload, live phone camera and RTSP / HLS camera feeds are supported. Its movement rules are ported from `video_biomech/analysis.py` and cross-checked against this app's simulated athletes. The WebView shell above remains an option for showing the full dashboard.

The Video Biomechanics Lab in this web app also gained a "Live camera stream (RTSP / HTTP URL)" source (`video_biomech/stream.py`). It captures a few seconds from the feed and analyses them like an upload. The server must be on the same network as the camera.
