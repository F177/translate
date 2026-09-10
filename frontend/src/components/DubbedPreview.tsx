import { useEffect, useRef } from 'react'

interface DubbedPreviewProps {
  videoSrc: string | null
  audioSrc: string | null
  maxHeight?: number
}

/** Plays the original video muted alongside the synthesized narration audio, kept in
 * sync via play/pause/seek mirroring -- previews the dub without needing a server-side
 * video/audio mux (ffmpeg etc). Good enough for review; the real deliverable for
 * CapCut is the downloadable audio file itself. */
export default function DubbedPreview({ videoSrc, audioSrc, maxHeight = 220 }: DubbedPreviewProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const audioRef = useRef<HTMLAudioElement | null>(null)

  useEffect(() => {
    if (videoRef.current) videoRef.current.currentTime = 0
    if (audioRef.current) audioRef.current.currentTime = 0
  }, [audioSrc])

  if (!videoSrc || !audioSrc) {
    return (
      <div
        className="panel"
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          minHeight: 140,
          color: 'var(--text-dim)',
          fontSize: 12.5,
          textAlign: 'center',
          padding: 12,
        }}
      >
        Synthesize the script to preview the dub here
      </div>
    )
  }

  return (
    <div>
      <video
        ref={videoRef}
        src={videoSrc}
        muted
        controls
        style={{ width: '100%', borderRadius: 10, background: '#000', maxHeight }}
        onPlay={() => audioRef.current?.play().catch(() => {})}
        onPause={() => audioRef.current?.pause()}
        onSeeked={() => {
          if (videoRef.current && audioRef.current) {
            audioRef.current.currentTime = videoRef.current.currentTime
          }
        }}
        onTimeUpdate={() => {
          const video = videoRef.current
          const audio = audioRef.current
          if (video && audio && Math.abs(video.currentTime - audio.currentTime) > 0.25) {
            audio.currentTime = video.currentTime
          }
        }}
      />
      <audio ref={audioRef} src={audioSrc} style={{ display: 'none' }} />
    </div>
  )
}
