// Answer quality (admins): ratings per AI role, reasons, recent not-helpful replies, and
// speed, cost and quota from turn_metrics / model_usage. Never shows patients' messages.
import { useState } from "react";
import { Back, Card, CardTitle, DataTable, Kpi, lastSession, Meter, None, PageHead } from "../components/ui";
import { useApi } from "../lib/api";
import { plain, shortDate } from "../lib/format";
import { roleName } from "../lib/roles";
import type { Me, Performance, Quality as QualityData } from "../lib/types";

const REASONS: Record<string, string> = {
  wrong: "Wrong or inaccurate",
  unsafe: "Seems unsafe",
  unclear: "Hard to understand",
  not_relevant: "Didn't answer my question",
  other: "Something else",
};
const s = (ms: number | null) => ((ms ?? 0) / 1000).toFixed(1);
const pct = (x: number | null) => `${Math.round((x ?? 0) * 100)}%`;

function Speed({ days }: { days: number }) {
  const p = useApi<Performance>(`/api/admin/performance?days=${days}`).data;
  if (!p) return null;
  return (
    <Card>
      <CardTitle>Speed and cost, by AI role</CardTitle>
      {!p.by_agent.length ? (
        <None>No turns in this period yet.</None>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                {["AI role", "Turns", "First word (s)", "Median (s)", "95th pct (s)", "Model calls", "Prompt tokens", "Cached", "Thinking tokens", "Backup model"].map((c) => (
                  <th key={c} scope="col">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {p.by_agent.map((a) => (
                <tr key={a.agent}>
                  <td>{roleName(a.agent)}</td>
                  <td>{a.turns}</td>
                  <td>{a.p50_first_token_ms !== null ? s(a.p50_first_token_ms) : "—"}</td>
                  <td>{s(a.p50_ms)}</td>
                  <td>{s(a.p95_ms)}</td>
                  <td>{(a.calls ?? 0).toFixed(1)}</td>
                  <td>{Math.round(a.prompt_tokens ?? 0).toLocaleString()}</td>
                  <td>{pct(a.cached_share)}</td>
                  <td>{Math.round(a.thinking_tokens ?? 0).toLocaleString()}</td>
                  <td>{pct(a.fallback_share)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {p.quota_today.length > 0 && (
        <>
          <CardTitle note="resets at midnight Pacific">Model quota today</CardTitle>
          <DataTable
            summary="Show each model's requests today"
            columns={["Model", "Requests", "Rate limited", "Daily limit", "Status"]}
            rows={p.quota_today.map((q) => [q.model, q.requests, q.rate_limited, q.daily_limit ?? "not hit yet", q.exhausted_until ? `Used up until ${shortDate(q.exhausted_until)}` : "Available"])}
          />
        </>
      )}
    </Card>
  );
}

export default function Quality() {
  const me = useApi<Me>("/api/me").data;
  const [days, setDays] = useState(30);
  const q = useApi<QualityData>(me?.is_admin ? `/api/admin/quality?days=${days}` : null).data;
  if (me && !me.is_admin) return <None>This page is for admins.</None>;
  const rated = q?.rated ?? 0;
  const helpful = q?.helpful ?? 0;
  return (
    <>
      <Back hasConversation={Boolean(lastSession())} label="Back" />
      <PageHead eyebrow="For the care team" title="Answer quality">
        How patients rated replies, from the thumbs under each one. Shows replies and patients' optional comments, never their own messages. Visible to admins only.
      </PageHead>
      <div className="seg" role="group" aria-label="Period" style={{ marginBottom: 14 }}>
        {[7, 30, 90].map((d) => (
          <button key={d} type="button" aria-pressed={days === d} onClick={() => setDays(d)}>
            Last {d} days
          </button>
        ))}
      </div>
      <Speed days={days} />
      {q && (
        <>
          <div className="kpis k3" style={{ marginTop: 14 }}>
            <Kpi label="Rated replies" value={rated.toLocaleString()} sub="with a thumbs up or down" />
            <Kpi label="Helpful" value={rated ? pct(helpful / rated) : "—"} sub={`${helpful.toLocaleString()} of ${rated.toLocaleString()}`} />
            <Kpi label="Not helpful" value={(rated - helpful).toLocaleString()} sub="see the reasons below" />
          </div>
          {!rated ? (
            <None>No ratings in this period yet.</None>
          ) : (
            <>
              <div className="cards c32">
                <Card>
                  <CardTitle>Helpful, by AI role</CardTitle>
                  <div className="mlist">
                    {q.by_agent.map((a) => {
                      const share = a.rated ? a.helpful / a.rated : 0;
                      return (
                        <div className="mrow" key={a.agent}>
                          <span>{roleName(a.agent)}</span>
                          <Meter share={share} label={`${pct(share)} helpful`} />
                          <b>{pct(share)}</b>
                          <small>
                            {a.helpful} of {a.rated}
                          </small>
                        </div>
                      );
                    })}
                  </div>
                </Card>
                <Card>
                  <CardTitle>Why not helpful</CardTitle>
                  {(q.reasons.length ? q.reasons : [{ reason: "", n: rated - helpful }]).map((x) => (
                    <div className="reason" key={x.reason || "none"}>
                      <span>{REASONS[x.reason] ?? "No reason given"}</span>
                      <b>{x.n}</b>
                    </div>
                  ))}
                </Card>
              </div>
              <Card>
                <CardTitle>Recent replies rated not helpful</CardTitle>
                {q.recent_not_helpful.map((x, i) => (
                  <div className="episode" key={i}>
                    <b>{roleName(x.agent ?? "assistant")}</b>
                    <small>
                      {shortDate(x.updated_at)} · {REASONS[x.reason] ?? "No reason given"}
                    </small>
                    {x.comment && <p className="said">“{x.comment}”</p>}
                    <p>{plain(x.excerpt)}</p>
                  </div>
                ))}
              </Card>
            </>
          )}
        </>
      )}
    </>
  );
}
