// Typed client for backend/main.py's endpoints, plus a usePollingTask() hook for the
// submit-task / poll-progress pattern every GPU-bound endpoint uses.

import { useEffect, useRef, useState } from 'react'

export interface AppConfig {
  voicePresets: string[]
  targetLanguages: string[]
}

export interface Row {
  start: number
  end: number
  text: string
  translated_text: string
  voice: string
}

export interface TranscribeResult {
  language: string
  rows: Row[]
  taggedText: string
  originalText: string
  timingTable: [number, number, string][]
}

export interface SynthesizeResult {
  annotated: string
  translated: string
  audioUrl: string
}

export interface CustomVoice {
  key: string
  name: string
  description: string
}

export interface TaskStatus<T = unknown> {
  status: 'pending' | 'running' | 'done' | 'error'
  progress: number
  desc: string
  result: T | null
  error: string | null
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const detail = await res.json().catch(() => null)
    throw new Error((detail && detail.detail) || `Request failed: ${res.status}`)
  }
  return res.json() as Promise<T>
}

function postJson<T>(path: string, body: unknown): Promise<T> {
  return fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).then((res) => handleResponse<T>(res))
}

function getJson<T>(path: string): Promise<T> {
  return fetch(path).then((res) => handleResponse<T>(res))
}

export function getConfig(): Promise<AppConfig> {
  return getJson('/api/config')
}

export async function uploadVideo(file: File): Promise<{ videoId: string; url: string }> {
  const form = new FormData()
  form.append('file', file)
  return handleResponse(await fetch('/api/upload', { method: 'POST', body: form }))
}

export function transcribe(
  videoId: string,
  targetLang: string,
  autoDetectSpeakers: boolean,
): Promise<{ taskId: string }> {
  return postJson('/api/transcribe', { videoId, targetLang, autoDetectSpeakers })
}

export interface SynthesizeLine {
  start: number
  end: number
  text: string
}

export function synthesize(
  lines: SynthesizeLine[],
  language: string,
  draftMode: boolean,
  videoId: string | null,
  keepBackground: boolean,
): Promise<{ taskId: string }> {
  return postJson('/api/synthesize', { lines, language, draftMode, videoId, keepBackground })
}

export function voicePreviews(): Promise<{ taskId: string }> {
  return postJson('/api/voice-previews', {})
}

export function listVoices(): Promise<{ voices: CustomVoice[] }> {
  return getJson('/api/voices')
}

export function saveVoice(name: string, description: string): Promise<{ key: string; voices: CustomVoice[] }> {
  return postJson('/api/voices', { name, description })
}

export async function deleteVoice(key: string): Promise<{ voices: CustomVoice[] }> {
  return handleResponse(await fetch(`/api/voices/${encodeURIComponent(key)}`, { method: 'DELETE' }))
}

export function voiceSample(description: string, text: string): Promise<{ taskId: string }> {
  return postJson('/api/voice-sample', { description, text })
}

export function getTask<T>(taskId: string): Promise<TaskStatus<T>> {
  return getJson(`/api/tasks/${taskId}`)
}

export function listProjects(): Promise<{ projects: string[] }> {
  return getJson('/api/projects')
}

export function saveProject(
  name: string,
  language: string,
  taggedText: string,
  originalText: string,
): Promise<{ path: string; projects: string[] }> {
  return postJson('/api/projects', { name, language, taggedText, originalText })
}

export function loadProject(
  name: string,
): Promise<{ language: string; taggedText: string; originalText: string }> {
  return getJson(`/api/projects/${encodeURIComponent(name)}`)
}

export function quickDub(videoId: string, targetLang: string): Promise<{ taskId: string }> {
  return postJson('/api/quick-dub', { videoId, targetLang })
}

export function textToSpeech(text: string, voiceDescription: string): Promise<{ taskId: string }> {
  return postJson('/api/tts', { text, voiceDescription })
}

export async function voiceClone(
  text: string,
  referenceTranscript: string,
  referenceAudio: File,
): Promise<{ taskId: string }> {
  const form = new FormData()
  form.append('text', text)
  form.append('referenceTranscript', referenceTranscript)
  form.append('referenceAudio', referenceAudio)
  return handleResponse(await fetch('/api/voice-clone', { method: 'POST', body: form }))
}

/** Polls GET /api/tasks/{taskId} every second until the task finishes (done/error),
 * exposing the latest status. Pass null to reset/idle. */
export function usePollingTask<T>(taskId: string | null): TaskStatus<T> | null {
  const [status, setStatus] = useState<TaskStatus<T> | null>(null)
  const intervalRef = useRef<number | null>(null)

  useEffect(() => {
    setStatus(null)
    if (!taskId) return

    let cancelled = false
    const poll = async () => {
      try {
        const task = await getTask<T>(taskId)
        if (cancelled) return
        setStatus(task)
        if (task.status === 'done' || task.status === 'error') {
          if (intervalRef.current !== null) window.clearInterval(intervalRef.current)
        }
      } catch (e) {
        if (!cancelled) {
          setStatus({ status: 'error', progress: 0, desc: '', result: null, error: String(e) })
        }
      }
    }

    poll()
    intervalRef.current = window.setInterval(poll, 1000)
    return () => {
      cancelled = true
      if (intervalRef.current !== null) window.clearInterval(intervalRef.current)
    }
  }, [taskId])

  return status
}
