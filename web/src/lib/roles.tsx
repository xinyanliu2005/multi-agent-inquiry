// The AI care team. Deliberately not "doctor"/"nurse": licensed titles would misrepresent an
// AI (California AB 489, in force since 2026-01-01). Names match each prompt's first line and
// frontend/app.py's ROLES. Each role's icon appears on its welcome card and reply avatar only.
import type { ReactNode } from "react";

export type Role = { name: string; blurb: string; example: string; icon: ReactNode };

export const ROLES: Record<string, Role> = {
  inquiry: {
    name: "Care Navigator",
    blurb: "Talk through your symptoms. Get follow-up questions, how urgent it seems, and where to get care.",
    example: "I've had a headache and a mild fever for two days.",
    icon: (
      <>
        <circle cx="12" cy="12" r="8.5" />
        <path d="M15.2 8.8 13.3 13.3 8.8 15.2 10.7 10.7Z" />
      </>
    ),
  },
  knowledge: {
    name: "Health Librarian",
    blurb: "Ask about conditions, tests and medicines. Answers cite MedlinePlus from the U.S. National Library of Medicine.",
    example: "What is type 2 diabetes, and how is it managed?",
    icon: (
      <>
        <path d="M12 6.6C10.4 5.4 8.1 4.9 4.5 5v12.6c3.6-.1 5.9.4 7.5 1.6 1.6-1.2 3.9-1.7 7.5-1.6V5c-3.6-.1-5.9.4-7.5 1.6Z" />
        <path d="M12 6.6v12.6" />
      </>
    ),
  },
  report: {
    name: "Results Guide",
    blurb: "Attach a lab or exam report, or type your values. See what's outside the range and what to ask your doctor.",
    example: "My LDL cholesterol is 4.2 mmol/L. Is that high?",
    icon: (
      <>
        <path d="M7 3.5h7l4 4V20a.5.5 0 0 1-.5.5h-10A.5.5 0 0 1 7 20Z" />
        <path d="M14 3.5V8h4" />
        <path d="M9.5 17v-3M12 17v-5.5M14.5 17v-2" />
      </>
    ),
  },
  nutrition: {
    name: "Nutrition Coach",
    blurb: "Log your weight and meals, see calories in and out, and get ideas for what to eat tomorrow.",
    example: "Help me plan healthy meals for tomorrow.",
    icon: (
      <>
        <path d="M5.5 18.5C5.5 10 10.5 5.5 19 5c-.3 8.6-4.9 13.5-13.5 13.5Z" />
        <path d="M5.5 18.5 13.5 10.5" />
      </>
    ),
  },
  general: {
    name: "Front Desk",
    blurb: "Questions about this service, what it can do, and what's in your health record.",
    example: "What can you help me with?",
    icon: <path d="M5 6.5A1.5 1.5 0 0 1 6.5 5h11A1.5 1.5 0 0 1 19 6.5v8a1.5 1.5 0 0 1-1.5 1.5H11l-4 3.5V16h-.5A1.5 1.5 0 0 1 5 14.5Z" />,
  },
};

export const EMERGENCY_ICON = (
  <>
    <path d="M12 4.5 20.5 19h-17Z" />
    <path d="M12 10v4M12 16.8v.2" />
  </>
);
export const ASSISTANT_ICON = <path d="M12 6v12M6 12h12" />;

export function roleName(agent: string | null | undefined): string {
  const r = agent ? ROLES[agent] : undefined;
  return r ? `AI ${r.name}` : agent ? `AI ${agent[0].toUpperCase()}${agent.slice(1)}` : "Patient Assistant";
}

export const TOOL_STATUS: Record<string, string> = {
  search_medlineplus: "Checked MedlinePlus",
  get_preventive_checklist: "Checked MyHealthfinder",
  save_patient_info: "Updated your health record",
  get_health_record: "Checked your health record",
  get_nutrition_log: "Checked your weight and food log",
  get_tracker_log: "Checked your trackers",
  get_lab_history: "Lined up your lab results",
  get_report: "Read your report",
  ask_report: "Checked the original report",
  search_past_conversations: "Recalled earlier conversations",
  handoff: "Handed to the right teammate",
};
