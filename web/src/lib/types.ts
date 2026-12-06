// Shapes of the API's JSON, as this client uses them (see src/inquiry/api/routes/).

export type Session = {
  id: string;
  title: string | null;
  status: string;
  last_agent: string | null;
  updated_at?: string;
};

export type ChatMessage =
  | { role: "user"; text: string; attachments?: { id: string; filename: string; pages?: number }[] }
  | {
      role: "assistant";
      text: string;
      agent: string | null;
      kind: string | null;
      key?: string;
      rating?: "up" | "down";
    };

export type SessionDetail = {
  session: Session;
  messages: ChatMessage[];
  pending_interrupts: { type: string; field: string; label?: string; value: string; agent?: string }[];
};

export type RecordEntry = {
  id: string;
  section: string;
  text: string;
  source: "patient_entered" | "patient_confirmed";
  updated_at: string | null;
};

export type HealthRecord = {
  count: number;
  updated_at: string | null;
  sections: { section: string; label: string; entries: RecordEntry[] }[];
};

export type Document = {
  id: string;
  filename: string;
  status: "processing" | "ready" | "failed";
  pages: number | null;
  error: string | null;
};

export type Me = { user_id: string; is_admin: boolean };

export type Episode = { title?: string; topic?: string; summary?: string; ended_at?: string };

export type WeightEntry = {
  id: string;
  kind: "food" | "exercise";
  text: string;
  kcal: number | null;
  meal?: string;
  items?: { name: string; portion: string; kcal: number }[];
  confidence?: string;
  activity?: string;
  minutes?: number;
  source?: string;
};

export type WeightPlan = {
  units: "imperial" | "metric";
  goal_kg: number;
  height_cm: number;
  birth_year: number;
  sex: "female" | "male" | "unspecified";
  activity: string;
  pace_kg_week: number;
  screening_ok: boolean;
};

export type WeightDay = {
  date: string;
  weight_kg: number | null;
  eaten: number;
  target: number | null;
  burnt: number | null;
  maintenance: number | null;
  exercised: number;
  balance: number | null;
  food: WeightEntry[];
  exercise: WeightEntry[];
};

export type WeightOverview = {
  plan: WeightPlan | null;
  latest_weight: { kg: number; date: string } | null;
  change_7d_kg: number | null;
  day: WeightDay;
  trend: { date: string; weight_kg: number | null; eaten: number; burnt: number | null; balance: number | null }[];
  activity_labels: Record<string, string>;
  min_goal_kg: number | null;
};

export type Level = { label: string; tone: "ok" | "watch" | "high" | "urgent"; advice: string };

export type Reading = {
  id: string;
  kind: "bp" | "glucose" | "symptom";
  date: string;
  time?: string;
  note?: string;
  level?: Level;
  systolic?: number;
  diastolic?: number;
  pulse?: number | null;
  mg_dl?: number;
  timing?: string;
  symptom?: string;
  severity?: number;
};

export type LabPoint = {
  date: string;
  value: number | null;
  text: string;
  flag: string;
  reference_range: string;
  filename: string;
  page: number | string;
};

export type LabSeries = {
  key: string;
  name: string;
  unit: string;
  numeric: number;
  low: number | null;
  high: number | null;
  change: number | null;
  latest: LabPoint;
  points: LabPoint[];
};

export type Preventive = {
  profile: { age: number; sex: string; pregnant: boolean; sexually_active: boolean; tobacco_use: boolean } | null;
  done: Record<string, { on: string; note?: string }>;
  recommendations: {
    heading: string;
    about?: string;
    logo?: string;
    home?: string;
    categories: { name: string; heading: string }[];
    items: { id: string; title: string; url: string; category: string }[];
  } | null;
  error?: string;
};

export type Quality = {
  rated: number;
  helpful: number;
  by_agent: { agent: string; rated: number; helpful: number }[];
  reasons: { reason: string; n: number }[];
  recent_not_helpful: { agent: string | null; reason: string; comment: string; excerpt: string; updated_at: string }[];
};

export type Performance = {
  by_agent: {
    agent: string;
    turns: number;
    p50_ms: number | null;
    p95_ms: number | null;
    p50_first_token_ms: number | null;
    calls: number | null;
    prompt_tokens: number | null;
    cached_share: number | null;
    thinking_tokens: number | null;
    fallback_share: number | null;
  }[];
  quota_today: { model: string; requests: number; rate_limited: number; daily_limit: number | null; exhausted_until: string | null }[];
};
