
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
    private var lastResult = ""

    private val labeler = ImageLabeling.getClient(
        ImageLabelerOptions.Builder()
            .setConfidenceThreshold(0.50f)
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
            .setContentText("Analyzing your screen")
            .setSmallIcon(android.R.drawable.ic_menu_search)
            .build()

        startForeground(1, notification)

        val resultCode = intent.getIntExtra("resultCode", Activity.RESULT_CANCELED)

        val data = if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableExtra("data", Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra<Intent>("data")
        }

        if (data == null) {
            stopSelf()
            return START_NOT_STICKY
        }

        try {
            startCapture(resultCode, data)
        } catch (e: Exception) {
            Log.e("FlagBot", "Capture failed", e)
            stopSelf()
        }

        return START_NOT_STICKY
    }

    private fun startCapture(resultCode: Int, data: Intent) {
        val manager = getSystemService(
            Context.MEDIA_PROJECTION_SERVICE
        ) as MediaProjectionManager

        projection = manager.getMediaProjection(resultCode, data)

        thread = HandlerThread("FlagBotCapture").apply {
            start()
        }
        handler = Handler(thread!!.looper)

        val metrics = resources.displayMetrics
        val width = metrics.widthPixels
        val height = metrics.heightPixels
        val density = metrics.densityDpi

        imageReader = ImageReader.newInstance(
            width,
            height,
            PixelFormat.RGBA_8888,
            2
        )

        imageReader!!.setOnImageAvailableListener(
            { reader ->
                if (processing) return@setOnImageAvailableListener

                val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                processing = true

                try {
                    val input = InputImage.fromMediaImage(image, 0)

                    labeler.process(input)
                        .addOnSuccessListener { labels ->
                            val best = labels.maxByOrNull {
                                it.confidence
                            }

                            if (best != null) {
                                val name = best.text
                                val confidence = best.confidence

                                val output = if (
                                    name.contains("flag", ignoreCase = true) ||
                                    name.contains("banner", ignoreCase = true)
                                ) {
                                    "Possible flag detected"
                                } else {
                                    "Image: $name"
                                }

                                if (output != lastResult) {
                                    lastResult = output
                                    sendResult(output, confidence)
                                }
                            } else {
                                sendResult("Scanning...", 0f)
                            }
                        }
                        .addOnFailureListener {
                            Log.e("FlagBot", "Image analysis failed", it)
                        }
                        .addOnCompleteListener {
                            image.close()
                            processing = false
                        }

                } catch (e: Exception) {
                    image.close()
                    processing = false
                    Log.e("FlagBot", "Frame failed", e)
                }

            },
            handler
        )

        projection!!.registerCallback(
            object : MediaProjection.Callback() {
                override fun onStop() {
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
    }

    private fun sendResult(result: String, confidence: Float) {
        val intent = Intent(RESULT_ACTION).apply {
            setPackage(packageName)
            putExtra("result", result)
            putExtra("confidence", confidence)
        }
        sendBroadcast(intent)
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
