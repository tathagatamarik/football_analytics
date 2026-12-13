package app.prototype.videolab

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File

/**
 * Thin Android shell around the hosted Video Biomechanics Lab page (Streamlit).
 * - Opens BuildConfig.APP_URL full screen.
 * - Makes the page's video upload work: offers "record with the camera" or "pick from the gallery".
 * - Back button navigates inside the page first.
 * All analysis runs on the server; the phone only records and uploads the clip.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var web: WebView
    private var pending: ValueCallback<Array<Uri>>? = null
    private var recordUri: Uri? = null

    private val chooser = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
        val cb = pending ?: return@registerForActivityResult
        pending = null
        if (res.resultCode != RESULT_OK) { cb.onReceiveValue(null); return@registerForActivityResult }
        val picked = res.data?.data ?: res.data?.clipData?.getItemAt(0)?.uri
        val uri = picked ?: recordUri
        cb.onReceiveValue(if (uri != null) arrayOf(uri) else null)
    }

    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        web = WebView(this)
        setContentView(web)
        web.settings.apply {
            javaScriptEnabled = true          // Streamlit is a JavaScript app
            domStorageEnabled = true
            mediaPlaybackRequiresUserGesture = true
            allowFileAccess = false
        }
        web.webViewClient = object : WebViewClient() {
            override fun onReceivedError(view: WebView, req: WebResourceRequest, err: WebResourceError) {
                if (req.isForMainFrame) {
                    view.loadData(OFFLINE_HTML, "text/html", "utf-8")
                }
            }
        }
        web.webChromeClient = object : WebChromeClient() {
            override fun onShowFileChooser(view: WebView, cb: ValueCallback<Array<Uri>>, params: FileChooserParams): Boolean {
                pending?.onReceiveValue(null)
                pending = cb
                chooser.launch(buildChooser())
                return true
            }
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (web.canGoBack()) web.goBack() else finish()
            }
        })
        if (savedInstanceState == null) web.loadUrl(BuildConfig.APP_URL) else web.restoreState(savedInstanceState)
        Toast.makeText(this, "The first open can take up to a minute while the server wakes up.", Toast.LENGTH_LONG).show()
        web.visibility = View.VISIBLE
    }

    private fun buildChooser(): Intent {
        val gallery = Intent(Intent.ACTION_GET_CONTENT).apply {
            type = "video/*"
            addCategory(Intent.CATEGORY_OPENABLE)
        }
        val extras = mutableListOf<Intent>()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            val dir = File(cacheDir, "recordings").apply { mkdirs() }
            val file = File(dir, "clip_${System.currentTimeMillis()}.mp4")
            recordUri = FileProvider.getUriForFile(this, "$packageName.files", file)
            extras += Intent(MediaStore.ACTION_VIDEO_CAPTURE).apply {
                putExtra(MediaStore.EXTRA_OUTPUT, recordUri)
                putExtra(MediaStore.EXTRA_DURATION_LIMIT, 15)
                addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
            }
        }
        return Intent.createChooser(gallery, "Choose or record a clip").apply {
            putExtra(Intent.EXTRA_INITIAL_INTENTS, extras.toTypedArray())
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        web.saveState(outState)
    }

    companion object {
        const val OFFLINE_HTML = "<html><body style='background:#0E1117;color:#D6DCE4;font-family:sans-serif;" +
            "padding:24px'><h3>No connection</h3><p>The Video Lab needs internet: analysis runs on the server. " +
            "Check the connection and reopen the app.</p></body></html>"
    }
}
