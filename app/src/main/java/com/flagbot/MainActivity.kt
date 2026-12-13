
package com.flagbot

import android.app.Activity
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import android.view.Gravity
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView

class MainActivity : Activity() {

    private lateinit var resultText: TextView
    private lateinit var statusText: TextView
    private lateinit var projectionManager: MediaProjectionManager

    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action != ScreenCaptureService.RESULT_ACTION) return

            val result = intent.getStringExtra("result") ?: "Scanning..."
            val confidence = intent.getFloatExtra("confidence", 0f)

            resultText.text = result
            statusText.text = if (confidence >= 0.75f) {
                "Detection confidence: ${"%.0f".format(confidence * 100)}%"
            } else {
                "Searching for a recognizable flag..."
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        projectionManager =
            getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager

        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(28, 32, 28, 32)
            setBackgroundColor(0xFF101820.toInt())
        }

        fun makeText(value: String, size: Float): TextView {
            return TextView(this).apply {
                text = value
                textSize = size
                setTextColor(0xFFFFFFFF.toInt())
                gravity = Gravity.CENTER
                setPadding(8, 16, 8, 16)
            }
        }

        val title = makeText("🌎 FlagBot", 32f)
        val subtitle = makeText(
            "Live Flag Detection",
            18f
        )

        statusText = makeText("Ready to scan", 16f)
        resultText = makeText("No flag detected yet", 23f)

        val startButton = Button(this).apply {
            text = "START LIVE DETECTION"
            setOnClickListener {
                startActivityForResult(
                    projectionManager.createScreenCaptureIntent(),
                    100
                )
            }
        }

        val stopButton = Button(this).apply {
            text = "STOP DETECTION"
            setOnClickListener {
                stopService(
                    Intent(this@MainActivity, ScreenCaptureService::class.java)
                )
                statusText.text = "Detection stopped"
            }
        }

        layout.addView(title)
        layout.addView(subtitle)
        layout.addView(statusText)
        layout.addView(resultText)

        layout.addView(startButton)
        layout.addView(stopButton)

        setContentView(layout)
    }

    override fun onResume() {
        super.onResume()

        val filter = IntentFilter(ScreenCaptureService.RESULT_ACTION)

        if (android.os.Build.VERSION.SDK_INT >= 33) {
            registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("DEPRECATION")
            registerReceiver(receiver, filter)
        }
    }

    override fun onPause() {
        super.onPause()
        try {
            unregisterReceiver(receiver)
        } catch (_: Exception) {
        }
    }

    @Deprecated("Uses the screen capture permission result")
    override fun onActivityResult(
        requestCode: Int,
        resultCode: Int,
        data: Intent?
    ) {
        super.onActivityResult(requestCode, resultCode, data)

        if (requestCode == 100 && resultCode == RESULT_OK && data != null) {
            val serviceIntent = Intent(
                this,
                ScreenCaptureService::class.java
            ).apply {
                action = ScreenCaptureService.START_ACTION
                putExtra("resultCode", resultCode)
                putExtra("data", data)
            }

            if (android.os.Build.VERSION.SDK_INT >= 26) {
                startForegroundService(serviceIntent)
            } else {
                startService(serviceIntent)
            }

            statusText.text = "Screen capture starting..."
        }
    }
}
 