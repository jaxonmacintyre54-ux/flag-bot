package com.flagbot

import android.app.*
import android.content.Context
import android.content.Intent
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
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

class ScreenCaptureService : Service() {

    companion object {
        const val START_ACTION = "FLAGBOT_START"
        const val RESULT_ACTION = "com.flagbot.RESULT"
        const val CHANNEL_ID = "flagbot_capture"
        const val STOP_ACTION = "FLAGBOT_STOP"
    }

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    private var processing = false
    private var frameCount = 0

    private val labeler = ImageLabeling.getClient(
        ImageLabelerOptions.Builder()
            .setConfidenceThreshold(0.30f)
            .build()
    )

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    override fun onStartCommand(
        intent: Intent?,
        flags: Int,
        startId: Int
    ): Int {

        if (intent?.action == STOP_ACTION) {
            stopSelf()
            return START_NOT_STICKY
        }

        if (intent?.action != START_ACTION) {
            return START_NOT_STICKY
        }

        val notification = Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("FlagBot is running")
            .setContentText("Capturing your screen...")
            .setSmallIcon(android.R.drawable.ic_menu_search)
            .build()

        startForeground(1, notification)

        val resultCode = intent.getIntExtra(
            "resultCode",
            Activity.RESULT_CANCELED
        )

        val data = if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableExtra("data", Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra<Intent>("data")
        }

        if (data == null) {
            sendResult("ERROR: Missing screen permission data", 0f)
            stopSelf()
            return START_NOT_STICKY
        }

        try {
            startCapture(resultCode, data)
        } catch (e: Exception) {
            sendResult("ERROR: ${e.message}", 0f)
            Log.e("FlagBot", "Capture startup failed", e)
            stopSelf()
        }

        return START_NOT_STICKY
    }

    private fun startCapture(resultCode: Int, data: Intent) {

        sendResult("Starting screen capture...", 0f)

        val manager = getSystemService(
            Context.MEDIA_PROJECTION_SERVICE
        ) as MediaProjectionManager

        projection = manager.getMediaProjection(resultCode, data)

        if (projection == null) {
            throw IllegalStateException("MediaProjection unavailable")
        }

        thread = HandlerThread("FlagBotCapture").apply {
            start()
        }

        handler = Handler(thread!!.looper)

        val metrics = resources.displayMetrics

        val width = metrics.widthPixels.coerceAtLeast(1)
        val height = metrics.heightPixels.coerceAtLeast(1)
        val density = metrics.densityDpi

        imageReader = ImageReader.newInstance(
            width,
            height,
            PixelFormat.RGBA_8888,
            3
        )

        imageReader!!.setOnImageAvailableListener(
            { reader ->

                val image = reader.acquireLatestImage()
                    ?: return@setOnImageAvailableListener

                frameCount++

                if (frameCount == 1) {
                    sendResult("Screen capture working! Analyzing...", 0f)
                }

                if (processing) {
                    image.close()
                    return@setOnImageAvailableListener
                }

                processing = true

                try {
                    val input = InputImage.fromMediaImage(image, 0)

                    labeler.process(input)
                        .addOnSuccessListener { labels ->

                            val best = labels.maxByOrNull {
                                it.confidence
                            }

                            if (best != null) {
                                sendResult(
                                    "Screen: ${best.text}",
                                    best.confidence
                                )
                            } else {
                                sendResult(
                                    "Screen captured. No recognizable objects.",
                                    0f
                                )
                            }
                        }
                        .addOnFailureListener { error ->
                            sendResult(
                                "Recognition error: ${error.message}",
                                0f
                            )
                        }
                        .addOnCompleteListener {
                            image.close()
                            processing = false
                        }

                } catch (e: Exception) {
                    image.close()
                    processing = false

                    sendResult(
                        "Frame error: ${e.message}",
                        0f
                    )
                }

            },
            handler
        )

        projection!!.registerCallback(
            object : MediaProjection.Callback() {
                override fun onStop() {
                    sendResult("Screen capture stopped", 0f)
                    stopSelf()
                }
            },
            handler!!
        )

        virtualDisplay = projection!!.createVirtualDisplay(
            "FlagBot",
            width,
            height,
            density,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface,
            null,
            handler
        )

        if (virtualDisplay == null) {
            throw IllegalStateException("Virtual display creation failed")
        }

        sendResult("Screen capture active! Waiting for frames...", 0f)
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

            getSystemService(NotificationManager::class.java)
                .createNotificationChannel(channel)
        }
    }

    override fun onDestroy() {
        virtualDisplay?.release()
        imageReader?.close()
        projection?.stop()
        thread?.quitSafely()
        labeler.close()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
