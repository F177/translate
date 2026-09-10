import { Download, FileText, FolderCog, ListVideo, Sparkles, Upload, Wand2 } from 'lucide-react'
import { useRef, useState } from 'react'
import type { AppConfig, Row, SynthesizeResult, TranscribeResult } from '../api'
import { synthesize, transcribe, uploadVideo, usePollingTask } from '../api'
import DubbedPreview from '../components/DubbedPreview'
import ProjectPanel from '../components/ProjectPanel'
import ScriptEditor, { type ScriptEditorHandle, type ScriptLine } from '../components/ScriptEditor'
import TaskProgress from '../components/TaskProgress'
import VideoPlayer, { type VideoPlayerHandle } from '../components/VideoPlayer'
import VoicePreviewPanel from '../components/VoicePreviewPanel'

interface VoiceAssignmentPageProps {
  config: AppConfig
}

function buildScriptLine(row: Row): string {
  const text = (row.translated_text || row.text || '').trim()
  return row.voice ? `[${row.voice}] ${text}` : text
}

export default function VoiceAssignmentPage({ config }: VoiceAssignmentPageProps) {
  const [videoId, setVideoId] = useState<string | null>(null)
  const [videoUrl, setVideoUrl] = useState<string | null>(null)
  const [targetLang, setTargetLang] = useState(config.targetLanguages[0] ?? 'pt')
  const [autoDetectSpeakers, setAutoDetectSpeakers] = useState(false)
  const [uploadError, setUploadError] = useState<string | null>(null)

  const [transcribeTaskId, setTranscribeTaskId] = useState<string | null>(null)
  const transcribeTask = usePollingTask<TranscribeResult>(transcribeTaskId)

  const [language, setLanguage] = useState('')
  const [lines, setLines] = useState<ScriptLine[]>([])
  const [originalText, setOriginalText] = useState('')

  const [draftMode, setDraftMode] = useState(true)
  const [keepBackground, setKeepBackground] = useState(true)
  const [synthesizeTaskId, setSynthesizeTaskId] = useState<string | null>(null)
  const synthesizeTask = usePollingTask<SynthesizeResult>(synthesizeTaskId)
  const [audioUrl, setAudioUrl] = useState<string | null>(null)
  const [synthesizeError, setSynthesizeError] = useState<string | null>(null)

  const videoRef = useRef<VideoPlayerHandle>(null)
  const scriptRef = useRef<ScriptEditorHandle>(null)

  // Apply the just-finished transcription result to editable state exactly once, the
  // instant polling reports "done" -- guarded so re-renders while idle don't re-run it.
  if (transcribeTask?.status === 'done' && transcribeTask.result && transcribeTaskId && lines.length === 0) {
    const result = transcribeTask.result
    setLanguage(result.language)
    setOriginalText(result.originalText)
    setLines(
      result.rows
        .filter((r) => (r.translated_text || r.text || '').trim())
        .map((r) => ({ start: r.start, end: r.end, text: buildScriptLine(r) })),
    )
  }
  if (synthesizeTask?.status === 'done' && synthesizeTask.result && audioUrl !== synthesizeTask.result.audioUrl) {
    setAudioUrl(synthesizeTask.result.audioUrl)
  }

  const taggedText = lines.map((l) => l.text).join('\n')

  const handleUpload = async (file: File) => {
    setUploadError(null)
    try {
      const { videoId: id, url } = await uploadVideo(file)
      setVideoId(id)
      setVideoUrl(url)
      // Reset downstream state so an old transcript can't be mistaken for the new video.
      setTranscribeTaskId(null)
      setLines([])
      setOriginalText('')
      setAudioUrl(null)
    } catch (e) {
      setUploadError(String(e))
    }
  }

  const startTranscribe = async () => {
    if (!videoId) return
    setLines([])
    const { taskId } = await transcribe(videoId, targetLang, autoDetectSpeakers)
    setTranscribeTaskId(taskId)
  }

  const startSynthesize = async () => {
    setSynthesizeError(null)
    try {
      const { taskId } = await synthesize(lines, language || targetLang, draftMode, videoId, keepBackground)
      setAudioUrl(null)
      setSynthesizeTaskId(taskId)
    } catch (e) {
      setSynthesizeError(String(e))
    }
  }

  return (
    <div className="col" style={{ gap: 18 }}>
      <div className="toolbar">
        <label className="row" style={{ gap: 8 }}>
          <button className="ghost" style={{ pointerEvents: 'none' }}>
            <Upload size={14} />
            Video
          </button>
          <input
            type="file"
            accept="video/*"
            style={{ maxWidth: 220 }}
            onChange={(e) => {
              const file = e.target.files?.[0]
              if (file) handleUpload(file)
            }}
          />
        </label>
        <select value={targetLang} onChange={(e) => setTargetLang(e.target.value)}>
          {config.targetLanguages.map((lang) => (
            <option key={lang} value={lang}>
              {lang}
            </option>
          ))}
        </select>
        <label className="checkbox-pill">
          <input
            type="checkbox"
            checked={autoDetectSpeakers}
            onChange={(e) => setAutoDetectSpeakers(e.target.checked)}
          />
          Auto-detect speakers
        </label>
        <button className="primary" onClick={startTranscribe} disabled={!videoId}>
          <Wand2 size={14} />
          Transcribe
        </button>
        {transcribeTask?.status === 'done' && (
          <span className="field-label">Source language: {language || '(unknown)'}</span>
        )}
      </div>
      {uploadError && <div className="error-banner">{uploadError}</div>}
      <TaskProgress task={transcribeTask} />

      <div className="workspace">
        <div className="col" style={{ gap: 18 }}>
          <div className="panel">
            <div className="panel-header">
              <ListVideo size={14} />
              Original
            </div>
            <div className="panel-body">
              <VideoPlayer ref={videoRef} src={videoUrl} maxHeight={220} />
            </div>
          </div>
          <div className="panel">
            <div className="panel-header">
              <ListVideo size={14} />
              Dubbed preview
            </div>
            <div className="panel-body">
              <DubbedPreview videoSrc={videoUrl} audioSrc={audioUrl} maxHeight={220} />
            </div>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <Sparkles size={14} />
            Voice assignment script
            <span className="spacer" />
            <span style={{ fontWeight: 400, textTransform: 'none', letterSpacing: 0 }}>
              timing + tags, one line per row
            </span>
          </div>
          <div className="panel-body col">
            <span className="field-label">
              Each row is one line of the final script: click ▶ to seek, pick a voice from the
              dropdown (or type a tag like <code>[voice2]</code> directly in the text), adjust
              start/end, and use + to add lines.
            </span>
            <ScriptEditor
              ref={scriptRef}
              lines={lines}
              onChange={setLines}
              voicePresets={config.voicePresets}
              onSeek={(s) => videoRef.current?.seek(s)}
            />
            <VoicePreviewPanel
              voicePresets={config.voicePresets}
              onInsertVoice={(voice) => scriptRef.current?.insertTag(voice)}
            />
          </div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <FileText size={14} />
          Original transcript
          <span className="spacer" />
          <span style={{ fontWeight: 400, textTransform: 'none', letterSpacing: 0 }}>for comparison / reference</span>
        </div>
        <div className="panel-body">
          <textarea
            value={originalText}
            onChange={(e) => setOriginalText(e.target.value)}
            rows={4}
            style={{ width: '100%' }}
          />
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <Sparkles size={14} />
          Synthesize
        </div>
        <div className="panel-body col">
          <div className="row wrap">
            <label className="checkbox-pill" title="Keeps the original video's music/ambience under the dub (vocals removed). First synthesize for a video takes longer while this runs once.">
              <input type="checkbox" checked={keepBackground} onChange={(e) => setKeepBackground(e.target.checked)} />
              Keep background audio/music
            </label>
            <label className="checkbox-pill">
              <input type="checkbox" checked={draftMode} onChange={(e) => setDraftMode(e.target.checked)} />
              Draft mode (faster, lower quality)
            </label>
            <button className="primary" onClick={startSynthesize} disabled={!taggedText.trim()}>
              <Sparkles size={14} />
              Synthesize
            </button>
          </div>
          {synthesizeError && <div className="error-banner">{synthesizeError}</div>}
          <TaskProgress task={synthesizeTask} />
          {audioUrl && (
            <div className="col" style={{ gap: 8 }}>
              <audio controls src={audioUrl} style={{ width: '100%' }} />
              <a
                href={audioUrl}
                download
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  alignSelf: 'flex-start',
                  padding: '7px 14px',
                  borderRadius: 6,
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-strong)',
                  color: 'var(--text)',
                  fontSize: 13,
                  fontWeight: 500,
                  textDecoration: 'none',
                }}
              >
                <Download size={14} />
                Download audio (.wav) -- ready to drop into CapCut
              </a>
            </div>
          )}
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <FolderCog size={14} />
          Project
        </div>
        <div className="panel-body">
          <ProjectPanel
            language={language || targetLang}
            taggedText={taggedText}
            originalText={originalText}
            onLoad={(data) => {
              setLanguage(data.language)
              setOriginalText(data.originalText)
              setLines(
                data.taggedText
                  .split('\n')
                  .map((t) => t.trim())
                  .filter(Boolean)
                  .map((text) => ({ start: 0, end: 0, text })),
              )
            }}
          />
        </div>
      </div>
    </div>
  )
}
