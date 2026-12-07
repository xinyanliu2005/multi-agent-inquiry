// The signature: the pine "Your AI care team" desk. The lit chip is the AI role handling
// the conversation; it steps back (compact) inside a conversation or page.
import { ROLES } from "../lib/roles";
import { useConfig } from "../lib/config";

export function Desk({ active, compact }: { active?: string | null; compact: boolean }) {
  const cfg = useConfig();
  return (
    <>
      <div className={`desk${compact ? " compact" : ""}`}>
        <div className="desk-top">
          <div className="mark" aria-hidden="true" />
          <div>
            <div className="desk-eyebrow">Your AI care team</div>
            <div className="desk-title">Patient Assistant</div>
          </div>
        </div>
        <div className="desk-row" aria-label="AI roles">
          {active === "emergency" && (
            <span className="chip alarm">
              <i />
              Emergency guidance
            </span>
          )}
          {Object.entries(ROLES).map(([key, role]) => (
            <span key={key} className={`chip${key === active ? " on" : ""}`} aria-current={key === active ? "true" : undefined}>
              <i />
              {role.name}
            </span>
          ))}
        </div>
      </div>
      <div className="note">
        General health information, not a diagnosis. In an emergency, call <b>{cfg.emergency_number}</b>.
      </div>
    </>
  );
}
