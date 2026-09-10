import { forwardRef, useImperativeHandle, useRef } from 'react'

export interface VideoPlayerHandle {
  seek: (seconds: number) => void
}

interface VideoPlayerProps {
  src: string | null
  onTimeUpdate?: (seconds: number) => void
  maxHeight?: number
}

const VideoPlayer = forwardRef<VideoPlayerHandle, VideoPlayerProps>(function VideoPlayer(
  { src, onTimeUpdate, maxHeight = 420 },
  ref,
) {
  const videoRef = useRef<HTMLVideoElement | null>(null)

  useImperativeHandle(ref, () => ({
    seek(seconds: number) {
      const video = videoRef.current
      if (!video) return
      video.currentTime = seconds
      video.play().catch(() => {
        /* autoplay may be blocked; user can press play manually */
      })
    },
  }))

  if (!src) {
    return (
      <div
        className="panel"
        style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', minHeight: 240, color: 'var(--text-dim)' }}
      >
        No video uploaded yet
      </div>
    )
  }

  return (
    <video
      ref={videoRef}
      src={src}
      controls
      style={{ width: '100%', borderRadius: 10, background: '#000', maxHeight }}
      onTimeUpdate={(e) => onTimeUpdate?.(e.currentTarget.currentTime)}
    />
  )
})

export default VideoPlayer
