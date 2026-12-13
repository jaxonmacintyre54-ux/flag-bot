package com.flagbot

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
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
import org.json.JSONArray
import java.nio.ByteBuffer

class ScreenCaptureService : Service() {
    companion object {
        const val START_ACTION = "FLAGBOT_START"
        const val RESULT_ACTION = "com.flagbot.RESULT"
        const val CHANNEL_ID = "flagbot_capture"
        const val STOP_ACTION = "FLAGBOT_STOP"
        private const val TAG = "FlagBot"
        private const val SAMPLE_W = 48
        private const val SAMPLE_H = 32
    }

    private data class FlagTemplate(val code: String, val name: String, val pixels: IntArray)
    private data class Match(val template: FlagTemplate, val score: Float)

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    @Volatile private var processing = false
    private var frameCount = 0
    private var candidateCode: String? = null
    private var candidateCount = 0
    private var lastCandidates = ""
    private var scanLeftPercent = 0
    private var scanTopPercent = 0
    private var scanWidthPercent = 100
    private var scanHeightPercent = 50
    private val quadX = floatArrayOf(0f, 1f, 1f, 0f)
    private val quadY = floatArrayOf(0f, 0f, 1f, 1f)
    private var templates: List<FlagTemplate> = emptyList()
    private var windowManager: WindowManager? = null
    private var scanBoxView: ScanBoxView? = null
    private var scanBoxParams: WindowManager.LayoutParams? = null
    private val overlayPanelHeight: Int get() = (76 * resources.displayMetrics.density).toInt()

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        loadFlagTemplates()
    }

    private fun loadFlagTemplates() {
        try {
            val json = assets.open("flag_templates.json").bufferedReader().use { it.readText() }
            val array = JSONArray(json)
            val loaded = ArrayList<FlagTemplate>(array.length())
            for (i in 0 until array.length()) {
                val item = array.getJSONObject(i)
                val values = item.getJSONArray("pixels")
                if (values.length() != SAMPLE_W * SAMPLE_H * 3) continue
                val pixels = IntArray(SAMPLE_W * SAMPLE_H)
                for (p in pixels.indices) {
                    val r = values.getInt(p * 3)
                    val g = values.getInt(p * 3 + 1)
                    val b = values.getInt(p * 3 + 2)
                    pixels[p] = Color.rgb(r, g, b)
                }
                loaded.add(FlagTemplate(item.getString("code"), item.getString("name"), pixels))
            }
            templates = loaded
            Log.i(TAG, "Loaded ${templates.size} flag templates")
        } catch (e: Exception) {
            Log.e(TAG, "Could not load flag templates", e)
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
            if (templates.isEmpty()) {
                sendResult("ERROR: Flag reference data did not load", 0f)
                stopSelf()
                return START_NOT_STICKY
            }
            scanLeftPercent = intent.getIntExtra("scanLeft", 0).coerceIn(0, 80)
            scanTopPercent = intent.getIntExtra("scanTop", 0).coerceIn(0, 80)
            scanWidthPercent = intent.getIntExtra("scanWidth", 100).coerceIn(20, 100 - scanLeftPercent)
            scanHeightPercent = intent.getIntExtra("scanHeight", 50).coerceIn(20, 100 - scanTopPercent)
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
        return builder.setContentTitle("FlagBot is running")
            .setContentText("Checking the upper half of your screen...")
            .setSmallIcon(android.R.drawable.ic_menu_search)
            .setOngoing(true)
            .build()
    }


    private fun showScanBox() {
        if (scanBoxView != null) return
        windowManager = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val density = resources.displayMetrics.density
        val boxWidth = (resources.displayMetrics.widthPixels * 0.82f).toInt()
        val boxHeight = (boxWidth / 1.55f).toInt().coerceAtLeast((120 * density).toInt())
        val panelHeight = overlayPanelHeight
        val params = WindowManager.LayoutParams(boxWidth, boxHeight + panelHeight,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT).apply {
            gravity = android.view.Gravity.TOP or android.view.Gravity.START
            x = (resources.displayMetrics.widthPixels - boxWidth) / 2
            y = (160 * density).toInt()
        }
        val box = ScanBoxView(this) { xs, ys ->
            val dm = resources.displayMetrics
            for (i in 0..3) {
                quadX[i] = ((params.x + xs[i]) / dm.widthPixels.toFloat()).coerceIn(0f, 1f)
                quadY[i] = ((params.y + ys[i] - panelHeight) / dm.heightPixels.toFloat()).coerceIn(0f, 1f)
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
            px[0] = 0f; py[0] = topInset
            px[1] = w; py[1] = topInset
            px[2] = w; py[2] = topInset + h
            px[3] = 0f; py[3] = topInset + h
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

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            canvas.drawRect(0f, 0f, width.toFloat(), panelTop, panelPaint)
            canvas.drawText("TOP FLAG MATCHES  •  SCORE, NOT PROBABILITY", 10f, 17f * resources.displayMetrics.density, candidatePaint)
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
            return true
        }
    }

    private fun hideScanBox() {
        try { scanBoxView?.let { windowManager?.removeView(it) } } catch (_: Exception) {}
        scanBoxView = null
        scanBoxParams = null
        windowManager = null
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
        imageReader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 3)
        imageReader!!.setOnImageAvailableListener({ reader ->
            val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
            frameCount++
            if (frameCount == 1) sendResult("Screen capture working. Preparing flag scan...", 0f)
            if (processing || frameCount % 10 != 0) {
                image.close()
                return@setOnImageAvailableListener
            }

            processing = true
            var bitmap: Bitmap? = null
            try {
                bitmap = rgbaImageToBitmap(image)
                image.close()
                val result = detectFlag(bitmap!!)
                if (result != null && result.score >= 0.78f) {
                    if (candidateCode == result.template.code) {
                        candidateCount++
                    } else {
                        candidateCode = result.template.code
                        candidateCount = 1
                    }
                    if (candidateCount >= 2) {
                        sendResult("Flag detected: ${result.template.name} (${result.template.code})", result.score)
                    } else {
                        sendResult("Checking possible flag...", result.score)
                    }
                } else {
                    candidateCode = null
                    candidateCount = 0
                    sendResult("Scanning selected area for a flag...", result?.score ?: 0f)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Frame analysis failed", e)
                sendResult("Frame error: ${e.localizedMessage ?: e.javaClass.simpleName}", 0f)
            } finally {
                bitmap?.recycle()
                processing = false
            }
        }, captureHandler)

        projection!!.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                sendResult("Screen capture stopped", 0f)
                stopCapture()
                stopSelf()
            }
        }, captureHandler!!)

        virtualDisplay = projection!!.createVirtualDisplay(
            "FlagBot", width, height, metrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface, null, captureHandler
        ) ?: throw IllegalStateException("Virtual display creation failed")
        sendResult("Screen capture active. Scanning selected area...", 0f)
    }

    // Rectifies the four user-selected screen corners into a flat flag sample.
    private fun detectFlag(bitmap: Bitmap): Match? {
        if (templates.isEmpty()) return null
        val sampled = IntArray(SAMPLE_W * SAMPLE_H)
        for (sy in 0 until SAMPLE_H) {
            val v = (sy + 0.5f) / SAMPLE_H
            for (sx in 0 until SAMPLE_W) {
                val u = (sx + 0.5f) / SAMPLE_W
                val topX = quadX[0] * (1f - u) + quadX[1] * u
                val topY = quadY[0] * (1f - u) + quadY[1] * u
                val bottomX = quadX[3] * (1f - u) + quadX[2] * u
                val bottomY = quadY[3] * (1f - u) + quadY[2] * u
                val nx = topX * (1f - v) + bottomX * v
                val ny = topY * (1f - v) + bottomY * v
                val x = (nx * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
                val y = (ny * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
                sampled[sy * SAMPLE_W + sx] = bitmap.getPixel(x, y)
            }
        }
        val ranked = templates.map { Match(it, compareTemplateScore(sampled, it)) }
            .sortedByDescending { it.score }
        val best = ranked.firstOrNull() ?: return null
        val topThree = ranked.take(3)
        lastCandidates = topThree.mapIndexed { index, match ->
            "${index + 1}. ${match.template.name}  ${(match.score * 100).toInt()}%"
        }.joinToString(" | ")
        val panelLines = topThree.mapIndexed { index, match ->
            "${index + 1}. ${match.template.name}  ${(match.score * 100).toInt()}%"
        }.toMutableList()
        while (panelLines.size < 3) panelLines.add("${panelLines.size + 1}. —")
        scanBoxView?.post { scanBoxView?.setCandidates(panelLines) }
        val runnerUp = ranked.getOrNull(1)?.score ?: 0f
        return if (best.score >= 0.82f && best.score - runnerUp >= 0.025f) best else null
    }

    private fun compareTemplateScore(sampled: IntArray, template: FlagTemplate): Float {
        // Colour error is the main signal. Estimate only a small global display shift.
        var redShift = 0
        var greenShift = 0
        var blueShift = 0
        for (i in sampled.indices) {
            val a = sampled[i]
            val b = template.pixels[i]
            redShift += ((a shr 16) and 255) - ((b shr 16) and 255)
            greenShift += ((a shr 8) and 255) - ((b shr 8) and 255)
            blueShift += (a and 255) - (b and 255)
        }
        redShift = (redShift / sampled.size).coerceIn(-32, 32)
        greenShift = (greenShift / sampled.size).coerceIn(-32, 32)
        blueShift = (blueShift / sampled.size).coerceIn(-32, 32)

        var colourError = 0L
        for (i in sampled.indices) {
            val a = sampled[i]
            val b = template.pixels[i]
            val er = (((b shr 16) and 255) + redShift).coerceIn(0, 255)
            val eg = (((b shr 8) and 255) + greenShift).coerceIn(0, 255)
            val eb = ((b and 255) + blueShift).coerceIn(0, 255)
            colourError += kotlin.math.abs(((a shr 16) and 255) - er)
            colourError += kotlin.math.abs(((a shr 8) and 255) - eg)
            colourError += kotlin.math.abs((a and 255) - eb)
        }
        val colourScore = 1f - colourError.toFloat() / (sampled.size * 3f * 255f)

        // Compare horizontal and vertical colour transitions too. This helps
        // distinguish flags that use similar colours in different layouts.
        var edgeError = 0L
        var edgeCount = 0
        for (y in 0 until SAMPLE_H) {
            for (x in 0 until SAMPLE_W) {
                val i = y * SAMPLE_W + x
                if (x + 1 < SAMPLE_W) {
                    val j = i + 1
                    edgeError += kotlin.math.abs(channelLuma(sampled[i]) - channelLuma(sampled[j]) -
                        channelLuma(template.pixels[i]) + channelLuma(template.pixels[j]))
                    edgeCount++
                }
                if (y + 1 < SAMPLE_H) {
                    val j = i + SAMPLE_W
                    edgeError += kotlin.math.abs(channelLuma(sampled[i]) - channelLuma(sampled[j]) -
                        channelLuma(template.pixels[i]) + channelLuma(template.pixels[j]))
                    edgeCount++
                }
            }
        }
        val edgeScore = 1f - edgeError.toFloat() / (edgeCount * 255f)
        return (colourScore * 0.78f + edgeScore * 0.22f).coerceIn(0f, 1f)
    }

    private fun channelLuma(color: Int): Int =
        (((color shr 16) and 255) * 30 + ((color shr 8) and 255) * 59 + (color and 255) * 11) / 100
    private fun compareTemplates(sampled: IntArray): Match {
        var best: Match? = null
        val count = sampled.size.toFloat()

        for (template in templates) {
            // Estimate a small per-channel brightness/colour shift before comparing.
            // This helps when a screen recording or display changes the flag's colours.
            var redShift = 0
            var greenShift = 0
            var blueShift = 0
            for (i in sampled.indices) {
                val actual = sampled[i]
                val expected = template.pixels[i]
                redShift += ((actual shr 16) and 0xFF) - ((expected shr 16) and 0xFF)
                greenShift += ((actual shr 8) and 0xFF) - ((expected shr 8) and 0xFF)
                blueShift += (actual and 0xFF) - (expected and 0xFF)
            }
            redShift = (redShift / sampled.size).coerceIn(-48, 48)
            greenShift = (greenShift / sampled.size).coerceIn(-48, 48)
            blueShift = (blueShift / sampled.size).coerceIn(-48, 48)

            var error = 0L
            for (i in sampled.indices) {
                val actual = sampled[i]
                val expected = template.pixels[i]
                val expectedR = (((expected shr 16) and 0xFF) + redShift).coerceIn(0, 255)
                val expectedG = (((expected shr 8) and 0xFF) + greenShift).coerceIn(0, 255)
                val expectedB = ((expected and 0xFF) + blueShift).coerceIn(0, 255)
                error += kotlin.math.abs(((actual shr 16) and 0xFF) - expectedR)
                error += kotlin.math.abs(((actual shr 8) and 0xFF) - expectedG)
                error += kotlin.math.abs((actual and 0xFF) - expectedB)
            }

            val score = 1f - error.toFloat() / (count * 3f * 255f)
            if (best == null || score > best.score) best = Match(template, score)
        }
        return best!!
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
        hideScanBox()
        try { virtualDisplay?.release() } catch (_: Exception) {}
        virtualDisplay = null
        try { imageReader?.setOnImageAvailableListener(null, null) } catch (_: Exception) {}
        try { imageReader?.close() } catch (_: Exception) {}
        imageReader = null
        try { projection?.stop() } catch (_: Exception) {}
        projection = null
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
