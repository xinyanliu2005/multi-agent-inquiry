"""AI Nutrition Coach: weight plan feedback and meal ideas from the patient's own log.
Tools: get_nutrition_log, get_health_record, get_tracker_log (blood sugar), handoff."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF
from inquiry.tools.health_record import GET_HEALTH_RECORD
from inquiry.tools.nutrition import GET_NUTRITION_LOG
from inquiry.tools.past_conversations import SEARCH_PAST_CONVERSATIONS
from inquiry.tools.trackers import GET_TRACKER_LOG

NUTRITION = AgentConfig(
    name="nutrition",
    system_prompt=prompts.load("nutrition"),
    tools=(
        GET_NUTRITION_LOG,
        GET_HEALTH_RECORD,
        GET_TRACKER_LOG,
        HANDOFF,
        SEARCH_PAST_CONVERSATIONS,
    ),
    # Advice must rest on the patient's actual numbers, even on a lighter fallback model.
    must_start_with=("get_nutrition_log", "handoff"),
)
