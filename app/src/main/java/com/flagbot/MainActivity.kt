package com.flagbot

import android.app.Activity
import android.content.BroadcastReceiver
import android.content.Context
import android.content.ClipData
import android.content.ClipboardManager
import android.widget.Toast
import android.content.Intent
import android.content.IntentFilter
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.Gravity
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.SeekBar
import android.widget.ScrollView

class MainActivity : Activity() {
    private lateinit var resultText: TextView
    private lateinit var statusText: TextView
    private lateinit var projectionManager: MediaProjectionManager
    private var receiverRegistered = false
    private var lastCopiedFlag: String? = null
    private var scanLeft = 0
    private var scanTop = 0
    private var scanWidth = 100
    private var scanHeight = 50

    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action != ScreenCaptureService.RESULT_ACTION) return

            val result = intent.getStringExtra("result") ?: "Scanning..."
            val confidence = intent.getFloatExtra("confidence", 0f)

            resultText.text = result
            val detectedName = Regex("^Flag detected: (.+?) \\([A-Z]{2,3}\\)$").find(result)?.groupValues?.get(1)
            if (detectedName != null && detectedName != lastCopiedFlag) {
                val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                clipboard.setPrimaryClip(ClipData.newPlainText("Flag name", detectedName))
                lastCopiedFlag = detectedName
                Toast.makeText(this@MainActivity, "$detectedName copied — paste it into TikTok chat", Toast.LENGTH_SHORT).show()
            } else if (detectedName == null && (result.startsWith("Scanning") || result.startsWith("Screen capture"))) {
                lastCopiedFlag = null
            }
            statusText.text = if (result.startsWith("ERROR:") ||
                result.startsWith("Frame error:") ||
                result.startsWith("Recognition error:")) {
                "Detection error"
            } else if (confidence >= 0.75f) {
                "Detection confidence: ${"%.0f".format(confidence * 100)}%"
            } else {
                "Screen capture active"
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

        fun makeText(value: String, size: Float): TextView =
            TextView(this).apply {
                text = value
                textSize = size
                setTextColor(0xFFFFFFFF.toInt())
                gravity = Gravity.CENTER
                setPadding(8, 16, 8, 16)
            }

        val title = makeText("🌎 FlagBot", 32f)
        val subtitle = makeText("Live Flag Detection", 18f)
        statusText = makeText("Ready to scan", 16f)
        resultText = makeText("No flag detected yet", 23f)

        val startButton = Button(this).apply {
            text = "START LIVE DETECTION"
            setOnClickListener {
                if (Build.VERSION.SDK_INT >= 23 && !Settings.canDrawOverlays(this@MainActivity)) {
                    statusText.text = "Allow FlagBot to display over TikTok, then tap START again."
                    startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                        android.net.Uri.parse("package:$packageName")))
                    return@setOnClickListener
                }
                statusText.text = "Waiting for screen-sharing permission..."
                startActivityForResult(projectionManager.createScreenCaptureIntent(), 100)
            }
        }

        val stopButton = Button(this).apply {
            text = "STOP DETECTION"
            setOnClickListener {
                val stopIntent = Intent(this@MainActivity, ScreenCaptureService::class.java).apply {
                    action = ScreenCaptureService.STOP_ACTION
                }
                if (Build.VERSION.SDK_INT >= 26) stopService(stopIntent)
                else stopService(stopIntent)
                statusText.text = "Detection stopped"
                resultText.text = "No flag detected"
                lastCopiedFlag = null
            }
        }

        layout.addView(title)
        layout.addView(subtitle)
        layout.addView(statusText)
        layout.addView(resultText)

        fun addScanControl(label: String, initial: Int, onChanged: (Int) -> Unit) {
            val controlLabel = makeText(label + ": " + initial + "%", 14f)
            layout.addView(controlLabel)
            val seek = SeekBar(this).apply {
                max = 100
                progress = initial
                setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                        controlLabel.text = label + ": " + progress + "%"
                        onChanged(progress)
                    }
                    override fun onStartTrackingTouch(seekBar: SeekBar?) {}
                    override fun onStopTrackingTouch(seekBar: SeekBar?) {}
                })
            }
            layout.addView(seek)
        }

        layout.addView(makeText("Detection area — drag the green square over the flag. Drag its bottom-right corner to resize.", 16f))
        addScanControl("Move left / right", scanLeft) { scanLeft = it.coerceIn(0, 80); scanWidth = scanWidth.coerceIn(20, 100 - scanLeft) }
        addScanControl("Move up / down", scanTop) { scanTop = it.coerceIn(0, 80); scanHeight = scanHeight.coerceIn(20, 100 - scanTop) }
        addScanControl("Area width", scanWidth) { scanWidth = it.coerceIn(20, 100 - scanLeft) }
        addScanControl("Area height", scanHeight) { scanHeight = it.coerceIn(20, 100 - scanTop) }
        layout.addView(startButton)
        layout.addView(stopButton)
        setContentView(ScrollView(this).apply { addView(layout) })

        registerResultReceiver()
    }

    private fun registerResultReceiver() {
        if (receiverRegistered) return
        val filter = IntentFilter(ScreenCaptureService.RESULT_ACTION)
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("DEPRECATION")
            registerReceiver(receiver, filter)
        }
        receiverRegistered = true
    }

    override fun onDestroy() {
        if (receiverRegistered) {
            unregisterReceiver(receiver)
            receiverRegistered = false
        }
        super.onDestroy()
    }

    @Deprecated("Uses the screen capture permission result")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)

        if (requestCode != 100) return
        if (resultCode != RESULT_OK || data == null) {
            statusText.text = "Screen-sharing permission was not granted"
            return
        }

        val serviceIntent = Intent(this, ScreenCaptureService::class.java).apply {
            action = ScreenCaptureService.START_ACTION
            putExtra("resultCode", resultCode)
            putExtra("data", data)
            putExtra("scanLeft", scanLeft)
            putExtra("scanTop", scanTop)
            putExtra("scanWidth", scanWidth)
            putExtra("scanHeight", scanHeight)
        }

        try {
            if (Build.VERSION.SDK_INT >= 26) startForegroundService(serviceIntent)
            else startService(serviceIntent)
            statusText.text = "Starting screen capture..."
        } catch (e: Exception) {
            statusText.text = "Could not start capture: ${e.message}"
        }
    }
}
