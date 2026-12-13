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
        private const val SAMPLE_W = 16
        private const val SAMPLE_H = 10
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
    private var scanLeftPercent = 0
    private var scanTopPercent = 0
    private var scanWidthPercent = 100
    private var scanHeightPercent = 50
    private var templates: List<FlagTemplate> = emptyList()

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

    // Searches only the upper half, testing likely flag rectangles at several sizes.
    private fun detectFlag(bitmap: Bitmap): Match? {
        if (templates.isEmpty()) return null
        val areaLeft = (bitmap.width * scanLeftPercent / 100f).toInt()
        val areaTop = (bitmap.height * scanTopPercent / 100f).toInt()
        val screenW = (bitmap.width * scanWidthPercent / 100f).toInt().coerceAtLeast(32)
        val areaH = (bitmap.height * scanHeightPercent / 100f).toInt().coerceAtLeast(20)
        val bestByCountry = HashMap<String, Match>()
        val widthFractions = floatArrayOf(0.40f, 0.50f, 0.62f, 0.74f, 0.88f, 0.96f)
        val aspectRatios = floatArrayOf(1.50f, 1.60f, 1.80f)

        for (fraction in widthFractions) {
            val boxW = (screenW * fraction).toInt().coerceAtLeast(32)
            for (aspect in aspectRatios) {
                val boxH = (boxW / aspect).toInt().coerceAtLeast(20)
                if (boxH > areaH) continue
                val stepX = (boxW / 2).coerceAtLeast(1)
                val stepY = (boxH / 2).coerceAtLeast(1)
                val maxX = (screenW - boxW).coerceAtLeast(0)
                val maxY = (areaH - boxH).coerceAtLeast(0)
                var y = 0
                while (y <= maxY) {
                    var x = 0
                    while (x <= maxX) {
                        val sampled = sampleRegion(bitmap, areaLeft + x, areaTop + y, boxW, boxH)
                        val match = compareTemplates(sampled)
                        val old = bestByCountry[match.template.code]
                        if (old == null || match.score > old.score) {
                            bestByCountry[match.template.code] = match
                        }
                        x += stepX
                    }
                    if (y == maxY) break
                    y = (y + stepY).coerceAtMost(maxY)
                }
            }
        }

        val ranked = bestByCountry.values.sortedByDescending { it.score }
        if (ranked.isEmpty()) return null
        val first = ranked[0]
        val second = ranked.getOrNull(1)?.score ?: 0f
        // Require both a strong pixel match and separation from the next country.
        return if (first.score >= 0.78f && first.score - second >= 0.04f) first else null
    }

    private fun sampleRegion(bitmap: Bitmap, left: Int, top: Int, width: Int, height: Int): IntArray {
        val sampled = IntArray(SAMPLE_W * SAMPLE_H)
        for (sy in 0 until SAMPLE_H) {
            val y = (top + ((sy + 0.5f) * height / SAMPLE_H)).toInt().coerceIn(0, bitmap.height - 1)
            for (sx in 0 until SAMPLE_W) {
                val x = (left + ((sx + 0.5f) * width / SAMPLE_W)).toInt().coerceIn(0, bitmap.width - 1)
                sampled[sy * SAMPLE_W + sx] = bitmap.getPixel(x, y)
            }
        }
        return sampled
    }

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
            putExtra("result", result)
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
