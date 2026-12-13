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
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import java.nio.ByteBuffer

class ScreenCaptureService : Service() {
    companion object {
        const val START_ACTION = "FLAGBOT_START"
        const val RESULT_ACTION = "com.flagbot.RESULT"
        const val CHANNEL_ID = "flagbot_capture"
        const val STOP_ACTION = "FLAGBOT_STOP"
        private const val TAG = "FlagBot"
    }

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    @Volatile private var processing = false
    private var frameCount = 0

    private val labeler by lazy {
        ImageLabeling.getClient(
            ImageLabelerOptions.Builder()
                .setConfidenceThreshold(0.30f)
                .build()
        )
    }

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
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
                startForeground(
                    1,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
                )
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
        val builder = if (Build.VERSION.SDK_INT >= 26) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
        return builder
            .setContentTitle("FlagBot is running")
            .setContentText("Capturing your screen...")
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
        val density = metrics.densityDpi

        imageReader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 3)
        imageReader!!.setOnImageAvailableListener({ reader ->
            val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
            frameCount++

            if (frameCount == 1) {
                sendResult("Screen capture working. Analyzing frames...", 0f)
            }

            if (processing) {
                image.close()
                return@setOnImageAvailableListener
            }

            processing = true
            var bitmap: Bitmap? = null
            try {
                bitmap = rgbaImageToBitmap(image)
                image.close()

                val frameBitmap = bitmap ?: throw IllegalStateException("Could not create frame bitmap")
                val input = InputImage.fromBitmap(frameBitmap, 0)
                labeler.process(input)
                    .addOnSuccessListener { labels ->
                        val best = labels.maxByOrNull { it.confidence }
                        if (best != null) {
                            sendResult("Screen content: ${best.text}", best.confidence)
                        } else {
                            sendResult("Screen captured. No recognizable objects.", 0f)
                        }
                    }
                    .addOnFailureListener { error ->
                        Log.e(TAG, "ML Kit recognition failed", error)
                        sendResult("Recognition error: ${error.localizedMessage ?: "unknown error"}", 0f)
                    }
                    .addOnCompleteListener {
                        frameBitmap.recycle()
                        processing = false
                    }
            } catch (e: Exception) {
                try { image.close() } catch (_: Exception) {}
                bitmap?.recycle()
                processing = false
                Log.e(TAG, "Frame processing failed", e)
                sendResult("Frame error: ${e.localizedMessage ?: e.javaClass.simpleName}", 0f)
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
            "FlagBot",
            width,
            height,
            density,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface,
            null,
            captureHandler
        ) ?: throw IllegalStateException("Virtual display creation failed")

        sendResult("Screen capture active. Waiting for frames...", 0f)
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
            val channel = NotificationChannel(
                CHANNEL_ID,
                "FlagBot Screen Capture",
                NotificationManager.IMPORTANCE_LOW
            )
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
        try { labeler.close() } catch (_: Exception) {}
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
