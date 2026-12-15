package com.flagbot

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.view.View
import android.view.MotionEvent
import android.view.WindowManager
import android.graphics.Color
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

class ScreenCaptureService : Service() {
    companion object {
        const val START_ACTION = "FLAGBOT_START"
        const val RESULT_ACTION = "com.flagbot.RESULT"
        const val CHANNEL_ID = "flagbot_capture"
        const val STOP_ACTION = "FLAGBOT_STOP"
        private const val TAG = "FlagBot"
        private const val MODEL_W = 96
        private const val MODEL_H = 64
    }

    private data class FlagLabel(val code: String, val name: String)
    private data class Match(val label: FlagLabel, val score: Float)

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    @Volatile private var processing = false
    private var latestFrameBitmap: Bitmap? = null
    private var scanTicker: Runnable? = null
    private var frameCount = 0
    private var processedFrameCount = 0
    private var lastSentResult = ""
    private var lastSentAtMs = 0L
    private var hasTrackedBounds = false
    private var trackedL = 0.18f
    private var trackedT = 0.12f
    private var trackedR = 0.70f
    private var trackedB = 0.47f
    private val recentMatches = ArrayList<Match>()
    private var lastCandidates = ""
    @Volatile private var lastRunnerUpScore = 0f
    private var scanLeftPercent = 0
    private var scanTopPercent = 0
    private var scanWidthPercent = 100
    private var scanHeightPercent = 100
    private val quadX = floatArrayOf(0f, 1f, 1f, 0f)
    private val quadY = floatArrayOf(0f, 0f, 1f, 1f)
    // Temporal smoothing keeps the overlay from snapping between nearby detections.
    private val smoothQuadX = FloatArray(4)
    private val smoothQuadY = FloatArray(4)
    private var hasSmoothQuad = false
    private var labels: List<FlagLabel> = emptyList()
    private var model: Interpreter? = null
    private var detector: Interpreter? = null
    private var detectorInput: ByteBuffer? = null
    private var detectorOutput: Array<FloatArray>? = null
    private var modelInput: ByteBuffer? = null
    private var modelOutput: Array<FloatArray>? = null
    private var windowManager: WindowManager? = null
    private var scanBoxView: ScanBoxView? = null
    private var scanBoxParams: WindowManager.LayoutParams? = null
    private val overlayPanelHeight: Int get() = (76 * resources.displayMetrics.density).toInt()

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        loadFlagModel()
        loadCornerDetector()
    }

    private fun loadCornerDetector() {
        try {
            val bytes = assets.open("flag_detector.tflite").use { it.readBytes() }
            val buffer = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
            buffer.put(bytes)
            buffer.rewind()
            detector = Interpreter(buffer, Interpreter.Options().apply { setNumThreads(2) })
            detectorInput = ByteBuffer.allocateDirect(160 * 160 * 3 * 4).order(ByteOrder.nativeOrder())
            detectorOutput = arrayOf(FloatArray(9))
            Log.i(TAG, "Loaded four-corner flag detector")
        } catch (e: Exception) {
            Log.w(TAG, "Corner detector is not installed yet; using existing scan", e)
            detector = null
        }
    }

    private fun loadFlagModel() {
        try {
            val json = assets.open("flag_labels.json").bufferedReader().use { it.readText() }
            val array = org.json.JSONArray(json)
            labels = (0 until array.length()).map { i ->
                val item = array.getJSONObject(i)
                FlagLabel(item.getString("code"), item.getString("name"))
            }
            val bytes = assets.open("flag_model.tflite").use { it.readBytes() }
            val buffer = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
            buffer.put(bytes)
            buffer.rewind()
            model = Interpreter(buffer, Interpreter.Options().apply { setNumThreads(3) })
            modelInput = ByteBuffer.allocateDirect(MODEL_H * MODEL_W * 3).order(ByteOrder.nativeOrder())
            modelOutput = arrayOf(FloatArray(labels.size))
            Log.i(TAG, "Loaded TFLite flag model: \${labels.size} classes")
        } catch (e: Exception) {
            Log.e(TAG, "Could not load flag AI model", e)
            model = null
            labels = emptyList()
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == STOP_ACTION) {
            stopCapture()
            stopSelf()
            return START_NOT_STICKY
        }
        if (intent?.action != START_ACTION) return START_NOT_STICKY

        try {
            val notification = buildNotification()
            if (Build.VERSION.SDK_INT >= 29) {
                startForeground(1, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
            } else {
                startForeground(1, notification)
            }

            val resultCode = intent.getIntExtra("resultCode", Activity.RESULT_CANCELED)
            val data: Intent? = if (Build.VERSION.SDK_INT >= 33) {
                intent.getParcelableExtra("data", Intent::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent.getParcelableExtra("data")
            }

            if (data == null || resultCode != Activity.RESULT_OK) {
                sendResult("ERROR: Missing or invalid screen permission data", 0f)
                stopSelf()
                return START_NOT_STICKY
            }
            if (model == null || labels.isEmpty()) {
                sendResult("ERROR: Flag AI model did not load", 0f)
                stopSelf()
                return START_NOT_STICKY
            }
            scanLeftPercent = intent.getIntExtra("scanLeft", 0).coerceIn(0, 80)
            scanTopPercent = intent.getIntExtra("scanTop", 0).coerceIn(0, 80)
            scanWidthPercent = intent.getIntExtra("scanWidth", 100).coerceIn(20, 100 - scanLeftPercent)
            scanHeightPercent = intent.getIntExtra("scanHeight", 100).coerceIn(20, 100 - scanTopPercent)
            showScanBox()
            startCapture(resultCode, data)
        } catch (e: Exception) {
            Log.e(TAG, "Capture startup failed", e)
            sendResult("ERROR: ${e.message ?: e.javaClass.simpleName}", 0f)
            stopCapture()
            stopSelf()
        }
        return START_NOT_STICKY
    }

    private fun buildNotification(): Notification {
        val builder = if (Build.VERSION.SDK_INT >= 26) Notification.Builder(this, CHANNEL_ID)
        else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
        val stopIntent = Intent(this, ScreenCaptureService::class.java).apply { action = STOP_ACTION }
        val stopPendingIntent = PendingIntent.getService(
            this, 42, stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or
                (if (Build.VERSION.SDK_INT >= 23) PendingIntent.FLAG_IMMUTABLE else 0)
        )
        return builder.setContentTitle("FlagBot is running")
            .setContentText("Screen taps are available. Use Stop to close FlagBot.")
            .setSmallIcon(android.R.drawable.ic_menu_search)
            .setOngoing(true)
            .addAction(android.R.drawable.ic_media_pause, "Stop FlagBot", stopPendingIntent)
            .build()
    }


    private fun showScanBox() {
        if (scanBoxView != null) return
        windowManager = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val density = resources.displayMetrics.density
        val boxWidth = resources.displayMetrics.widthPixels
        val boxHeight = resources.displayMetrics.heightPixels
        val panelHeight = overlayPanelHeight
        val params = WindowManager.LayoutParams(boxWidth, boxHeight + panelHeight,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT).apply {
            gravity = android.view.Gravity.TOP or android.view.Gravity.START
            x = 0
            y = 0
        }
        val box = ScanBoxView(this) { xs, ys ->
            val dm = resources.displayMetrics
            for (i in 0..3) {
                quadX[i] = ((params.x + xs[i]) / dm.widthPixels.toFloat()).coerceIn(0f, 1f)
                quadY[i] = ((params.y + ys[i]) / dm.heightPixels.toFloat()).coerceIn(0f, 1f)
            }
        }
        scanBoxView = box
        scanBoxParams = params
        try {
            windowManager?.addView(box, params)
            box.setInitialCorners(boxWidth.toFloat(), boxHeight.toFloat(), panelHeight.toFloat())
        } catch (e: Exception) {
            Log.e(TAG, "Could not show detection box", e)
            scanBoxView = null
            scanBoxParams = null
        }
    }

    private inner class ScanBoxView(
        context: Context,
        private val onCornersChanged: (FloatArray, FloatArray) -> Unit
    ) : View(context) {
        private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(0, 230, 150)
            style = Paint.Style.STROKE
            strokeWidth = 4f * resources.displayMetrics.density
        }
        private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(0, 230, 150)
            style = Paint.Style.FILL
        }
        private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 13f * resources.displayMetrics.density
        }
        private val px = floatArrayOf(0f, 0f, 0f, 0f)
        private var panelTop = 0f
        @Volatile private var candidateLines: List<String> = listOf("1  Scanning…", "2  —", "3  —")
        private val panelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(220, 12, 18, 24); style = Paint.Style.FILL }
        private val candidatePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 13f * resources.displayMetrics.density }
        private val py = floatArrayOf(0f, 0f, 0f, 0f)
        private var activeCorner = -1
        private var downX = 0f
        private var downY = 0f
        private val radius = 15f * resources.displayMetrics.density

        fun setInitialCorners(w: Float, h: Float, topInset: Float) {
            panelTop = topInset
            px[0] = w * 0.08f; py[0] = topInset + h * 0.08f
            px[1] = w * 0.92f; py[1] = topInset + h * 0.08f
            px[2] = w * 0.92f; py[2] = h * 0.62f
            px[3] = w * 0.08f; py[3] = h * 0.62f
            publish()
            invalidate()
        }

        private fun publish() {
            onCornersChanged(px.copyOf(), py.copyOf())
        }

        fun setCandidates(lines: List<String>) {
            candidateLines = lines
            postInvalidate()
        }

        fun setAutoQuad(xs: FloatArray, ys: FloatArray) {
            for (i in 0..3) {
                px[i] = (xs[i] * resources.displayMetrics.widthPixels).coerceIn(0f, width.toFloat())
                py[i] = (ys[i] * resources.displayMetrics.heightPixels).coerceIn(panelTop, height.toFloat())
            }
            publish(); invalidate()
        }

        fun setAutoBounds(l: Float, t: Float, r: Float, b: Float) {
            px[0] = l.coerceIn(0f, width.toFloat()); py[0] = t.coerceIn(panelTop, height.toFloat())
            px[1] = r.coerceIn(0f, width.toFloat()); py[1] = t.coerceIn(panelTop, height.toFloat())
            px[2] = r.coerceIn(0f, width.toFloat()); py[2] = b.coerceIn(panelTop, height.toFloat())
            px[3] = l.coerceIn(0f, width.toFloat()); py[3] = b.coerceIn(panelTop, height.toFloat())
            publish(); invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            canvas.drawRect(0f, 0f, width.toFloat(), panelTop, panelPaint)
            canvas.drawText("AI FLAG MATCHES  •  MODEL SCORES", 10f, 17f * resources.displayMetrics.density, candidatePaint)
            val lineHeight = 17f * resources.displayMetrics.density
            candidateLines.take(3).forEachIndexed { index, line ->
                canvas.drawText(line, 10f, (34f * resources.displayMetrics.density) + index * lineHeight, candidatePaint)
            }
            for (i in 0..3) {
                val next = (i + 1) % 4
                canvas.drawLine(px[i], py[i], px[next], py[next], linePaint)
                canvas.drawCircle(px[i], py[i], radius, handlePaint)
            }
            canvas.drawText("DRAG EACH CORNER", 12f, 24f * resources.displayMetrics.density, labelPaint)
        }

        override fun onTouchEvent(event: MotionEvent): Boolean {
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    downX = event.x
                    downY = event.y
                    var best = Float.MAX_VALUE
                    activeCorner = -1
                    for (i in 0..3) {
                        val dx = event.x - px[i]
                        val dy = event.y - py[i]
                        val distance = dx * dx + dy * dy
                        if (distance < best) { best = distance; activeCorner = i }
                    }
                    if (best > (radius * 3f) * (radius * 3f)) activeCorner = -1
                    return activeCorner >= 0
                }
                MotionEvent.ACTION_MOVE -> {
                    if (activeCorner < 0) return false
                    px[activeCorner] = event.x.coerceIn(0f, width.toFloat())
                    py[activeCorner] = event.y.coerceIn(panelTop, height.toFloat())
                    publish()
                    invalidate()
                    return true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    activeCorner = -1
                    return true
                }
            }
            return false
        }
    }

    private fun hideScanBox() {
        try { scanBoxView?.let { windowManager?.removeView(it) } } catch (_: Exception) {}
        scanBoxView = null
        scanBoxParams = null
        windowManager = null
        hasTrackedBounds = false
        hasSmoothQuad = false
    }

    private fun startCapture(resultCode: Int, data: Intent) {
        sendResult("Starting screen capture...", 0f)
        val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projection = manager.getMediaProjection(resultCode, data)
            ?: throw IllegalStateException("MediaProjection unavailable")

        captureThread = HandlerThread("FlagBotCapture").apply { start() }
        captureHandler = Handler(captureThread!!.looper)

        val metrics = resources.displayMetrics
        val width = metrics.widthPixels.coerceAtLeast(1)
        val height = metrics.heightPixels.coerceAtLeast(1)
        // A 720px-wide capture is enough for locating a flag and greatly
        // reduces the CPU cost of copying every screen pixel on each frame.
        val captureWidth = width.coerceAtMost(1080)
        val captureHeight = (height * captureWidth.toFloat() / width).toInt().coerceAtLeast(1)
        imageReader = ImageReader.newInstance(captureWidth, captureHeight, PixelFormat.RGBA_8888, 3)
        imageReader!!.setOnImageAvailableListener({ reader ->
            val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
            try {
                val fresh = rgbaImageToBitmap(image)
                val previous = latestFrameBitmap
                latestFrameBitmap = fresh
                previous?.recycle()
                frameCount++
                if (frameCount == 1) sendResult("Screen capture working. Preparing continuous flag scan...", 0f)
            } catch (e: Exception) {
                Log.e(TAG, "Could not refresh captured frame", e)
            } finally {
                image.close()
            }
        }, captureHandler)

        // Poll frequently; processing remains serialized by the processing guard.
        // acquireLatestImage keeps capture fresh rather than building a queue of stale frames.
        scanTicker = object : Runnable {
            override fun run() {
                analyzeLatestFrame()
                captureHandler?.postDelayed(this, 100L)
            }
        }
        captureHandler?.postDelayed(scanTicker!!, 100L)



        projection!!.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                sendResult("Screen capture stopped", 0f)
                stopCapture()
                stopSelf()
            }
        }, captureHandler!!)

        virtualDisplay = projection!!.createVirtualDisplay(
            "FlagBot", captureWidth, captureHeight, metrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface, null, captureHandler
        ) ?: throw IllegalStateException("Virtual display creation failed")
        sendResult("Screen capture active. Scanning the entire screen...", 0f)
    }

    private fun analyzeLatestFrame() {
        if (processing) return
        val bitmap = latestFrameBitmap ?: return
        processedFrameCount = frameCount
        processing = true
        try {
            val result = detectFlag(bitmap)
            if (result != null) {
                val margin = result.score - lastRunnerUpScore
                val instantMatch = result.score >= 0.72f && margin >= 0.18f
                val earlyMatch = result.score >= 0.34f && margin >= 0.06f
                if (earlyMatch || instantMatch) {
                    recentMatches.add(result)
                    while (recentMatches.size > 3) recentMatches.removeAt(0)
                    val sameFlag = recentMatches.filter { it.label.code == result.label.code }
                    if (instantMatch || sameFlag.size >= 2) {
                        val confirmed = sameFlag.lastOrNull() ?: result
                        val averagedScore = if (sameFlag.isNotEmpty())
                            sameFlag.map { it.score }.average().toFloat() else result.score
                        sendResult("Flag detected: ${confirmed.label.name} (${confirmed.label.code})", averagedScore)
                    } else {
                        sendResult("Checking possible flag across frames...", result.score)
                    }
                } else {
                    recentMatches.clear()
                    sendResult("Scanning the entire screen for a flag...", result.score)
                }
            } else {
                recentMatches.clear()
                sendResult("Scanning the entire screen for a flag...", 0f)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Frame analysis failed", e)
            sendResult("Frame error: ${e.localizedMessage ?: e.javaClass.simpleName}", 0f)
        } finally {
            processing = false
        }
    }

    // First pass: a small, deterministic coarse scan. Later frames stay locked
    // to the previous location and only test nearby positions. A full rescan is
    // used only when the tracked region no longer looks like a flag.
    // Fast path: one whole-ROI corner detection and one country classification.
    // If the detector misses, try a small set of fallback crops instead of
    // scanning dozens of overlapping windows on every frame.
    private fun detectFlag(bitmap: Bitmap): Match? {
        detectWithCornerModel(bitmap)?.let { return it }

        if (hasTrackedBounds) {
            setQuad(trackedL, trackedT, trackedR - trackedL, trackedB - trackedT)
            val tracked = classifyCurrentQuad(bitmap)
            if (tracked != null && tracked.score >= 0.28f &&
                tracked.score - lastRunnerUpScore >= 0.045f) {
                applyTrackedBox(bitmap)
                return tracked
            }
            hasTrackedBounds = false
        }

        val roiL = scanLeftPercent / 100f
        val roiT = scanTopPercent / 100f
        val roiW = scanWidthPercent / 100f
        val roiH = scanHeightPercent / 100f
        // Keep fallback windows in the real-world shape of a flag.
        // Screen coordinates are normalized independently, so on a portrait
        // display cropH must account for the screen's pixel aspect ratio.
        val screenAspect = bitmap.width.toFloat() / bitmap.height.toFloat()
        // Multi-scale "zoom" search: test progressively tighter flag-shaped
        // windows across the whole screen, so small on-screen flags are not missed.
        val scales = floatArrayOf(0.78f, 0.56f, 0.38f)
        val positions = arrayOf(
            0.20f to 0.20f, 0.50f to 0.20f, 0.80f to 0.20f,
            0.20f to 0.50f, 0.50f to 0.50f, 0.80f to 0.50f,
            0.20f to 0.80f, 0.50f to 0.80f, 0.80f to 0.80f
        )
        var best: Match? = null
        var bestQuality = -1f
        var bestRunnerUp = 0f
        var bestL = roiL
        var bestT = roiT
        var bestW = roiW
        var bestH = roiH
        for (scale in scales) {
            val cropW = (roiW * scale).coerceAtLeast(0.12f)
            val cropH = (cropW * screenAspect / 1.5f).coerceAtMost(roiH * 0.90f)
            if (cropH <= 0f) continue
            for ((cx, cy) in positions) {
                val left = (roiL + cx * roiW - cropW * 0.5f).coerceIn(roiL, roiL + roiW - cropW)
                val top = (roiT + cy * roiH - cropH * 0.5f).coerceIn(roiT, roiT + roiH - cropH)
                setQuad(left, top, cropW, cropH)
                val found = classifyCurrentQuad(bitmap) ?: continue
                val margin = found.score - lastRunnerUpScore
                val quality = found.score + margin * 0.6f
                if (quality > bestQuality) {
                    bestQuality = quality
                    best = found
                    bestRunnerUp = lastRunnerUpScore
                    bestL = left
                    bestT = top
                    bestW = cropW
                    bestH = cropH
                }
            }
        }
        if (best != null && best.score >= 0.30f &&
            best.score - bestRunnerUp >= 0.045f) {
            trackedL = bestL
            trackedT = bestT
            trackedR = bestL + bestW
            trackedB = bestT + bestH
            hasTrackedBounds = true
            lastRunnerUpScore = bestRunnerUp
            setQuad(bestL, bestT, bestW, bestH)
            applyTrackedBox(bitmap)
        } else {
            return null
        }
        return best
    }

    // Predicts the four flag corners directly from a downscaled full-screen frame.
    // The existing country classifier then examines only the detected quadrilateral.
    // Aggressive tiled scan: split the selected screen region into overlapping
    // windows so small flags are not reduced to a handful of pixels in one
    // whole-screen prediction. Run the lightweight corner detector on each
    // window, then classify only the strongest valid candidate.
    private fun detectWithCornerModel(bitmap: Bitmap): Match? {
        val net = detector ?: return null
        val input = detectorInput ?: return null
        val output = detectorOutput ?: return null
        val roiL = scanLeftPercent / 100f
        val roiT = scanTopPercent / 100f
        val roiW = scanWidthPercent / 100f
        val roiH = scanHeightPercent / 100f

        val tileW = (roiW * 0.62f).coerceAtMost(roiW)
        val tileH = (roiH * 0.28f).coerceAtMost(roiH)
        val xCenters = floatArrayOf(0.20f, 0.50f, 0.80f)
        val yCenters = floatArrayOf(0.14f, 0.38f, 0.62f, 0.86f)
        var bestConfidence = 0.38f
        var bestXs: FloatArray? = null
        var bestYs: FloatArray? = null

        // Bulk-read the frame once. Bitmap.getPixel inside hundreds of thousands
        // of inner-loop iterations is substantially slower on Android.
        val framePixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(framePixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)

        for (cy in yCenters) {
            for (cx in xCenters) {
                val left = (roiL + cx * roiW - tileW * 0.5f)
                    .coerceIn(roiL, roiL + roiW - tileW)
                val top = (roiT + cy * roiH - tileH * 0.5f)
                    .coerceIn(roiT, roiT + roiH - tileH)

                input.rewind()
                for (y in 0 until 160) {
                    val sy = ((top + (y + 0.5f) / 160f * tileH) * bitmap.height)
                        .toInt().coerceIn(0, bitmap.height - 1)
                    for (x in 0 until 160) {
                        val sx = ((left + (x + 0.5f) / 160f * tileW) * bitmap.width)
                            .toInt().coerceIn(0, bitmap.width - 1)
                        val color = framePixels[sy * bitmap.width + sx]
                        input.putFloat(((color shr 16) and 255) / 255f)
                        input.putFloat(((color shr 8) and 255) / 255f)
                        input.putFloat((color and 255) / 255f)
                    }
                }
                input.rewind()
                net.run(input, output)
                val p = output[0]
                val confidence = p[8]
                if (confidence <= bestConfidence) continue

                val xs = FloatArray(4) {
                    (left + p[it * 2].coerceIn(0f, 1f) * tileW).coerceIn(0f, 1f)
                }
                val ys = FloatArray(4) {
                    (top + p[it * 2 + 1].coerceIn(0f, 1f) * tileH).coerceIn(0f, 1f)
                }
                val minX = xs.minOrNull() ?: continue
                val maxX = xs.maxOrNull() ?: continue
                val minY = ys.minOrNull() ?: continue
                val maxY = ys.maxOrNull() ?: continue
                val area = (maxX - minX) * (maxY - minY)
                val pixelAspect = (maxX - minX) * bitmap.width /
                    ((maxY - minY) * bitmap.height).coerceAtLeast(1e-6f)
                if (area < 0.0035f || area > 0.65f ||
                    pixelAspect !in 1.05f..2.65f) continue

                var turnSign = 0f
                var valid = true
                for (i in 0..3) {
                    val j = (i + 1) % 4
                    val k = (i + 2) % 4
                    val cross = (xs[j] - xs[i]) * (ys[k] - ys[j]) -
                        (ys[j] - ys[i]) * (xs[k] - xs[j])
                    if (kotlin.math.abs(cross) < 0.00005f) {
                        valid = false
                        break
                    }
                    if (turnSign == 0f) turnSign = kotlin.math.sign(cross)
                    else if (kotlin.math.sign(cross) != turnSign) {
                        valid = false
                        break
                    }
                }
                if (!valid) continue
                for (i in 0..3) {
                    val j = (i + 1) % 4
                    val dx = xs[j] - xs[i]
                    val dy = ys[j] - ys[i]
                    if (dx * dx + dy * dy < 0.00025f) valid = false
                }
                if (!valid) continue

                bestConfidence = confidence
                bestXs = xs
                bestYs = ys
            }
        }

        val xs = bestXs ?: return null
        val ys = bestYs ?: return null
        for (i in 0..3) {
            quadX[i] = xs[i]
            quadY[i] = ys[i]
        }
        val match = classifyCurrentQuad(bitmap) ?: return null
        if (match.score < 0.24f ||
            match.score - lastRunnerUpScore < 0.025f) return null

        trackedL = xs.minOrNull() ?: return null
        trackedT = ys.minOrNull() ?: return null
        trackedR = xs.maxOrNull() ?: return null
        trackedB = ys.maxOrNull() ?: return null
        hasTrackedBounds = true
        applyTrackedQuad()
        return match
    }

    private fun applyTrackedQuad() {
        // Smooth movement instead of drawing every raw detector prediction.
        // The first valid detection locks immediately; later detections ease
        // toward the new position to prevent visible jitter.
        val alpha = 0.28f
        if (!hasSmoothQuad) {
            for (i in 0..3) {
                smoothQuadX[i] = quadX[i]
                smoothQuadY[i] = quadY[i]
            }
            hasSmoothQuad = true
        } else {
            for (i in 0..3) {
                smoothQuadX[i] += (quadX[i] - smoothQuadX[i]) * alpha
                smoothQuadY[i] += (quadY[i] - smoothQuadY[i]) * alpha
            }
        }
        val xs = smoothQuadX.copyOf()
        val ys = smoothQuadY.copyOf()
        scanBoxView?.post { scanBoxView?.setAutoQuad(xs, ys) }
    }

    private fun setQuad(left: Float, top: Float, width: Float, height: Float) {
        quadX[0] = left; quadY[0] = top
        quadX[1] = left + width; quadY[1] = top
        quadX[2] = left + width; quadY[2] = top + height
        quadX[3] = left; quadY[3] = top + height
    }

    private fun applyTrackedBox(bitmap: Bitmap) {
        val dm = resources.displayMetrics
        scanBoxView?.post {
            scanBoxView?.setAutoBounds(
                trackedL * dm.widthPixels, trackedT * dm.heightPixels,
                trackedR * dm.widthPixels, trackedB * dm.heightPixels
            )
        }
    }

    private fun classifyCurrentQuad(bitmap: Bitmap): Match? {
        val interpreter = model ?: return null
        val input = modelInput ?: return null
        val output = modelOutput ?: return null
        input.rewind()
        for (sy in 0 until MODEL_H) {
            val v = (sy + 0.5f) / MODEL_H
            for (sx in 0 until MODEL_W) {
                val u = (sx + 0.5f) / MODEL_W
                val tx = quadX[0] * (1f-u) + quadX[1] * u
                val ty = quadY[0] * (1f-u) + quadY[1] * u
                val bx = quadX[3] * (1f-u) + quadX[2] * u
                val by = quadY[3] * (1f-u) + quadY[2] * u
                val nx = tx * (1f-v) + bx * v
                val ny = ty * (1f-v) + by * v
                val color = bitmap.getPixel((nx * bitmap.width).toInt().coerceIn(0, bitmap.width-1),
                    (ny * bitmap.height).toInt().coerceIn(0, bitmap.height-1))
                input.put(((color shr 16) and 255).toByte())
                input.put(((color shr 8) and 255).toByte())
                input.put((color and 255).toByte())
            }
        }
        input.rewind()
        interpreter.run(input, output)
        val ranked = output[0].indices.sortedByDescending { output[0][it] }.take(3)
        val matches = ranked.map { Match(labels[it], output[0][it]) }
        lastRunnerUpScore = matches.getOrNull(1)?.score ?: 0f
        val lines = matches.mapIndexed { i, m -> "${i+1}. ${m.label.name}  ${(m.score*100).toInt()}% score" }.toMutableList()
        lastCandidates = lines.joinToString(" | ")
        while (lines.size < 3) lines.add("${lines.size+1}. —")
        scanBoxView?.post { scanBoxView?.setCandidates(lines) }
        return matches.firstOrNull()?.takeIf { it.label.code != "ZZZ" }
    }

    private fun rgbaImageToBitmap(image: Image): Bitmap {
        val plane = image.planes[0]
        val buffer: ByteBuffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val width = image.width
        val height = image.height
        val pixels = IntArray(width * height)
        for (y in 0 until height) {
            val rowStart = y * rowStride
            for (x in 0 until width) {
                val offset = rowStart + x * pixelStride
                val r = buffer.get(offset).toInt() and 0xFF
                val g = buffer.get(offset + 1).toInt() and 0xFF
                val b = buffer.get(offset + 2).toInt() and 0xFF
                val a = buffer.get(offset + 3).toInt() and 0xFF
                pixels[y * width + x] = Color.argb(a, r, g, b)
            }
        }
        return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
    }

    private fun sendResult(result: String, confidence: Float) {
        // Avoid flicker: repeat an unchanged status at most four times per second.
        val now = android.os.SystemClock.elapsedRealtime()
        if (result == lastSentResult && now - lastSentAtMs < 250L) return
        lastSentResult = result
        lastSentAtMs = now
        val broadcast = Intent(RESULT_ACTION).apply {
            setPackage(packageName)
            val shownResult = if (result.startsWith("Scanning selected area") && lastCandidates.isNotBlank()) {
                "No reliable match. Top matches: $lastCandidates"
            } else result
            putExtra("result", shownResult)
            putExtra("confidence", confidence)
        }
        sendBroadcast(broadcast)
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            val channel = NotificationChannel(CHANNEL_ID, "FlagBot Screen Capture", NotificationManager.IMPORTANCE_LOW)
            getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        }
    }

    private fun stopCapture() {
        scanTicker?.let { captureHandler?.removeCallbacks(it) }
        scanTicker = null
        latestFrameBitmap?.recycle()
        latestFrameBitmap = null
        hideScanBox()
        try { virtualDisplay?.release() } catch (_: Exception) {}
        virtualDisplay = null
        try { imageReader?.setOnImageAvailableListener(null, null) } catch (_: Exception) {}
        try { imageReader?.close() } catch (_: Exception) {}
        imageReader = null
        try { projection?.stop() } catch (_: Exception) {}
        projection = null
        try { model?.close() } catch (_: Exception) {}
        model = null
        try { detector?.close() } catch (_: Exception) {}
        detector = null
        try { captureThread?.quitSafely() } catch (_: Exception) {}
        captureThread = null
        captureHandler = null
    }

    override fun onDestroy() {
        stopCapture()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}