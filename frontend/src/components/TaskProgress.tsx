import type { TaskStatus } from '../api'

export default function TaskProgress({ task }: { task: TaskStatus<unknown> | null }) {
  if (!task || task.status === 'done') return null

  if (task.status === 'error') {
    return <div className="error-banner">{task.error || 'Something went wrong.'}</div>
  }

  const pct = Math.round((task.progress || 0) * 100)
  return (
    <div className="col" style={{ gap: 4 }}>
      <div
        style={{
          height: 6,
          background: 'var(--bg-panel-2)',
          borderRadius: 999,
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            height: '100%',
            width: `${pct}%`,
            background: 'var(--accent)',
            transition: 'width 0.3s',
          }}
        />
      </div>
      <div className="field-label">
        {task.desc || 'Working...'} ({pct}%)
      </div>
    </div>
  )
}
