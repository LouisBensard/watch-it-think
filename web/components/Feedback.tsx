import ui from "./ui.module.css";

interface ErrorNoticeProps {
  error: Error;
  onRetry?: () => void;
}

export function ErrorNotice({ error, onRetry }: Readonly<ErrorNoticeProps>) {
  return (
    <div className={ui.error} role="alert">
      <span>{error.message}</span>
      {onRetry && (
        <button type="button" className={ui.ghostButton} onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

interface SkeletonProps {
  width?: string | number;
  height?: string | number;
}

export function Skeleton({ width = "100%", height = 14 }: Readonly<SkeletonProps>) {
  return <div className={ui.skeleton} style={{ width, height }} aria-hidden="true" />;
}

export function WakeNotice() {
  return (
    <div className={ui.notice} role="status">
      <span className={ui.spinner} aria-hidden="true" />
      <span>Waking the server up. After a quiet spell the first request takes up to a minute while the models load.</span>
    </div>
  );
}
