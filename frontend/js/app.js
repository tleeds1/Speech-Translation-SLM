/**
 * Speech Translation SLM - Frontend Application
 * Simplified: Uses REST API only (no WebSocket)
 */

// API Configuration
const API_BASE = '';  // Same origin

// DOM Elements
const elements = {
    // Tabs
    tabBtns: document.querySelectorAll('.tab-btn'),
    tabPanes: document.querySelectorAll('.tab-pane'),

    // Real-time
    startRecord: document.getElementById('start-record'),
    stopRecord: document.getElementById('stop-record'),
    rtStatus: document.getElementById('rt-status'),
    rtOriginal: document.getElementById('rt-original'),
    rtTranslated: document.getElementById('rt-translated'),
    rtTts: document.getElementById('rt-tts'),
    rtSrcLang: document.getElementById('rt-src-lang'),
    rtTrgLang: document.getElementById('rt-trg-lang'),
    rtPlayback: document.getElementById('rt-playback'),
    rtDownload: document.getElementById('rt-download'),

    // File Upload
    uploadZone: document.getElementById('upload-zone'),
    audioFile: document.getElementById('audio-file'),
    translateFile: document.getElementById('translate-file'),
    fileStatus: document.getElementById('file-status'),
    fileOriginal: document.getElementById('file-original'),
    fileTranslated: document.getElementById('file-translated'),
    fileTts: document.getElementById('file-tts'),
    downloadSrt: document.getElementById('download-srt'),
    fileSrcLang: document.getElementById('file-src-lang'),
    fileTrgLang: document.getElementById('file-trg-lang'),
    generateSrt: document.getElementById('generate-srt'),

    // SRT
    srtUploadZone: document.getElementById('srt-upload-zone'),
    srtFile: document.getElementById('srt-file'),
    translateSrt: document.getElementById('translate-srt'),
    srtStatus: document.getElementById('srt-status'),
    srtResult: document.getElementById('srt-result'),
    downloadTranslatedSrt: document.getElementById('download-translated-srt'),
    srtSrcLang: document.getElementById('srt-src-lang'),
    srtTrgLang: document.getElementById('srt-trg-lang'),

    // Audio
    audioPlayer: document.getElementById('audio-player')
};

// State
let mediaRecorder = null;
let recordedChunks = [];
let recordedBlob = null;
let isRecording = false;
let lastTranslatedText = '';

// ============== TAB NAVIGATION ==============
elements.tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const tabId = btn.dataset.tab;
        elements.tabBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        elements.tabPanes.forEach(p => p.classList.remove('active'));
        document.getElementById(tabId).classList.add('active');
    });
});

// ============== REAL-TIME TRANSLATION ==============
if (elements.startRecord) {
    elements.startRecord.addEventListener('click', startRecording);
}
if (elements.stopRecord) {
    elements.stopRecord.addEventListener('click', stopRecording);
}
if (elements.rtTts) {
    elements.rtTts.addEventListener('click', () => playTTS(elements.rtTranslated.value, elements.rtTrgLang.value));
}
if (elements.rtPlayback) {
    elements.rtPlayback.addEventListener('click', playRecording);
}
if (elements.rtDownload) {
    elements.rtDownload.addEventListener('click', downloadRecording);
}

// Re-translate button for post-edit
const rtRetranslate = document.getElementById('rt-retranslate');
if (rtRetranslate) {
    rtRetranslate.addEventListener('click', retranslateText);
}

// Enable re-translate when original text is edited
if (elements.rtOriginal) {
    elements.rtOriginal.addEventListener('input', () => {
        if (rtRetranslate) rtRetranslate.disabled = !elements.rtOriginal.value.trim();
    });
}

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            audio: {
                sampleRate: 16000,
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true
            }
        });

        // Reset state
        recordedChunks = [];
        recordedBlob = null;
        isRecording = true;

        if (elements.rtOriginal) elements.rtOriginal.textContent = '';
        if (elements.rtTranslated) elements.rtTranslated.textContent = '';

        // Setup MediaRecorder
        const mimeType = MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : 'audio/mp4';
        mediaRecorder = new MediaRecorder(stream, { mimeType });

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                recordedChunks.push(event.data);
            }
        };

        mediaRecorder.onstop = async () => {
            // Create blob from all chunks
            recordedBlob = new Blob(recordedChunks, { type: mimeType });

            // Enable playback and download buttons
            if (elements.rtPlayback) elements.rtPlayback.disabled = false;
            if (elements.rtDownload) elements.rtDownload.disabled = false;

            // Process the entire recording
            setStatus(elements.rtStatus, '⏳ Processing audio...', 'processing');
            await processFullRecording(recordedBlob);
        };

        // Start recording - collect all data
        mediaRecorder.start();

        // Update UI
        elements.startRecord.disabled = true;
        elements.stopRecord.disabled = false;
        if (elements.rtPlayback) elements.rtPlayback.disabled = true;
        if (elements.rtDownload) elements.rtDownload.disabled = true;
        if (elements.rtTts) elements.rtTts.disabled = true;
        setStatus(elements.rtStatus, '🔴 Recording... Speak now, then click Stop', 'recording');

    } catch (error) {
        console.error('Failed to start recording:', error);
        setStatus(elements.rtStatus, 'Failed to access microphone: ' + error.message, 'error');
    }
}

async function processFullRecording(audioBlob) {
    try {
        const formData = new FormData();
        formData.append('audio', audioBlob, 'recording.webm');
        formData.append('src_lang', elements.rtSrcLang.value);
        formData.append('trg_lang', elements.rtTrgLang.value);

        setStatus(elements.rtStatus, '⏳ Transcribing and translating...', 'processing');

        const response = await fetch(`${API_BASE}/realtime/chunk`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.type === 'result' && data.original_text) {
            elements.rtOriginal.value = data.original_text;
            elements.rtTranslated.value = data.translated_text;
            lastTranslatedText = data.translated_text;
            if (elements.rtTts) elements.rtTts.disabled = false;
            if (rtRetranslate) rtRetranslate.disabled = false;
            setStatus(elements.rtStatus, '✅ Translation complete! You can edit and re-translate.', 'success');
        } else if (data.type === 'empty') {
            setStatus(elements.rtStatus, '⚠️ No speech detected. Try speaking louder or longer.', 'warning');
        } else if (data.type === 'error') {
            console.error('Translation error:', data.error);
            setStatus(elements.rtStatus, '❌ Error: ' + data.error, 'error');
        }
    } catch (error) {
        console.error('Processing error:', error);
        setStatus(elements.rtStatus, '❌ Error: ' + error.message, 'error');
    }
}

async function retranslateText() {
    const text = elements.rtOriginal.value.trim();
    if (!text) return;

    setStatus(elements.rtStatus, '⏳ Re-translating...', 'processing');
    if (rtRetranslate) rtRetranslate.disabled = true;

    try {
        const response = await fetch(`${API_BASE}/api/translate/text`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text: text,
                src_lang: elements.rtSrcLang.value,
                trg_lang: elements.rtTrgLang.value
            })
        });

        const data = await response.json();

        if (response.ok) {
            elements.rtTranslated.value = data.translated_text;
            lastTranslatedText = data.translated_text;
            if (elements.rtTts) elements.rtTts.disabled = false;
            setStatus(elements.rtStatus, '✅ Re-translation complete!', 'success');
        } else {
            throw new Error(data.detail || 'Translation failed');
        }
    } catch (error) {
        console.error('Re-translate error:', error);
        setStatus(elements.rtStatus, '❌ Error: ' + error.message, 'error');
    } finally {
        if (rtRetranslate) rtRetranslate.disabled = false;
    }
}

function stopRecording() {
    isRecording = false;

    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
        mediaRecorder.stream.getTracks().forEach(track => track.stop());
    }

    elements.startRecord.disabled = false;
    elements.stopRecord.disabled = true;
}

function playRecording() {
    if (recordedBlob && elements.audioPlayer) {
        const url = URL.createObjectURL(recordedBlob);
        elements.audioPlayer.src = url;
        elements.audioPlayer.play();
    }
}

function downloadRecording() {
    if (recordedBlob) {
        const url = URL.createObjectURL(recordedBlob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'recording.webm';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }
}

// ============== FILE UPLOAD TRANSLATION ==============
if (elements.uploadZone) {
    elements.uploadZone.addEventListener('click', () => elements.audioFile.click());
}
if (elements.audioFile) {
    elements.audioFile.addEventListener('change', handleFileSelect);
}
if (elements.translateFile) {
    elements.translateFile.addEventListener('click', translateAudioFile);
}
if (elements.fileTts) {
    elements.fileTts.addEventListener('click', () => playTTS(lastTranslatedText, elements.fileTrgLang.value));
}
if (elements.downloadSrt) {
    elements.downloadSrt.addEventListener('click', downloadSRT);
}

// Drag and drop
if (elements.uploadZone) {
    ['dragover', 'dragenter'].forEach(event => {
        elements.uploadZone.addEventListener(event, (e) => {
            e.preventDefault();
            elements.uploadZone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(event => {
        elements.uploadZone.addEventListener(event, (e) => {
            e.preventDefault();
            elements.uploadZone.classList.remove('dragover');
        });
    });

    elements.uploadZone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            elements.audioFile.files = files;
            handleFileSelect();
        }
    });
}

function handleFileSelect() {
    const file = elements.audioFile.files[0];
    if (file) {
        elements.uploadZone.classList.add('has-file');
        elements.uploadZone.querySelector('p').textContent = file.name;
        elements.translateFile.disabled = false;
    }
}

async function translateAudioFile() {
    const file = elements.audioFile.files[0];
    if (!file) return;

    setStatus(elements.fileStatus, '⏳ Uploading and processing...', 'processing');
    elements.translateFile.disabled = true;

    const formData = new FormData();
    formData.append('file', file);
    formData.append('src_lang', elements.fileSrcLang.value);
    formData.append('trg_lang', elements.fileTrgLang.value);
    formData.append('generate_srt', elements.generateSrt.checked);

    try {
        const response = await fetch(`${API_BASE}/api/translate/file`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            elements.fileOriginal.textContent = data.original_text;
            elements.fileTranslated.textContent = data.translated_text;
            lastTranslatedText = data.translated_text;
            elements.fileTts.disabled = false;

            if (data.srt) {
                currentSrtContent = data.srt;
                elements.downloadSrt.disabled = false;
            }

            setStatus(elements.fileStatus, `✅ Completed in ${data.inference_time?.toFixed(2) || 'N/A'}s`, 'success');
        } else {
            throw new Error(data.detail || 'Translation failed');
        }

    } catch (error) {
        console.error('Translation error:', error);
        setStatus(elements.fileStatus, `❌ Error: ${error.message}`, 'error');
    } finally {
        elements.translateFile.disabled = false;
    }
}

let currentSrtContent = null;

function downloadSRT() {
    if (!currentSrtContent) return;
    downloadFile(currentSrtContent, 'translated.srt', 'text/plain');
}

// ============== SRT TRANSLATION ==============
if (elements.srtUploadZone) {
    elements.srtUploadZone.addEventListener('click', () => elements.srtFile.click());
}
if (elements.srtFile) {
    elements.srtFile.addEventListener('change', handleSrtSelect);
}
if (elements.translateSrt) {
    elements.translateSrt.addEventListener('click', translateSrtFile);
}
if (elements.downloadTranslatedSrt) {
    elements.downloadTranslatedSrt.addEventListener('click', () => {
        downloadFile(elements.srtResult.value, 'translated.srt', 'text/plain');
    });
}

function handleSrtSelect() {
    const file = elements.srtFile.files[0];
    if (file) {
        elements.srtUploadZone.classList.add('has-file');
        elements.srtUploadZone.querySelector('p').textContent = file.name;
        elements.translateSrt.disabled = false;
    }
}

async function translateSrtFile() {
    const file = elements.srtFile.files[0];
    if (!file) return;

    setStatus(elements.srtStatus, '⏳ Translating...', 'processing');
    elements.translateSrt.disabled = true;

    const formData = new FormData();
    formData.append('file', file);
    formData.append('src_lang', elements.srtSrcLang.value);
    formData.append('trg_lang', elements.srtTrgLang.value);

    try {
        const response = await fetch(`${API_BASE}/api/translate/srt`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            elements.srtResult.value = data.srt_content;
            elements.downloadTranslatedSrt.disabled = false;
            setStatus(elements.srtStatus, `✅ Translated ${data.original_entries} entries`, 'success');
        } else {
            throw new Error(data.detail || 'Translation failed');
        }

    } catch (error) {
        console.error('SRT translation error:', error);
        setStatus(elements.srtStatus, `❌ Error: ${error.message}`, 'error');
    } finally {
        elements.translateSrt.disabled = false;
    }
}

// ============== TTS ==============
async function playTTS(text, language) {
    if (!text) return;

    try {
        const response = await fetch(`${API_BASE}/api/tts/generate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text: text,
                language: language,
                voice_gender: 'female'
            })
        });

        if (response.ok) {
            const blob = await response.blob();
            const url = URL.createObjectURL(blob);
            elements.audioPlayer.src = url;
            elements.audioPlayer.play();
        } else {
            const data = await response.json();
            console.error('TTS error:', data.detail);
        }

    } catch (error) {
        console.error('TTS error:', error);
    }
}

// ============== UTILITIES ==============
function setStatus(element, message, type = '') {
    if (!element) return;
    element.textContent = message;
    element.className = 'status';
    if (type) element.classList.add(type);
}

function downloadFile(content, filename, type) {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

// Initialize
console.log('Speech Translation SLM - Frontend loaded');
