from typing import List, Dict
from collections import defaultdict
from datetime import datetime, timezone
import threading
from fuzzywuzzy import fuzz
from pydantic import BaseModel, Field
from bot_config import config
from themer.theme_cache import themes as _themes, snapshot as _snapshot
from themer.theme_cache import invalidate as _invalidate, invalidate_all, info as _info, paths_for, checkpoint_path
from themer.theme_cache import state_for
from themer.theme_extraction import extract_scopes, tokens



class ThemePrompts(BaseModel):
    """Formats for the theme block substituted into the YAML {themes} placeholder.

    This is the memory index whispering its n-gram statistics into the persona
    prompt. Unknown modes fall through to the bullet format.
    """
    tagged_user: str = Field(default="User:{theme}")
    tagged_bot: str = Field(default="Bot:{theme}")
    sections: str = Field(default="Current User Preferences:\n{user_themes}\n\nYour Global Preferences:\n{global_themes}")
    just_user: str = Field(default="Current User Preferences:\n{user_themes}")
    just_global: str = Field(default="Your Global Preferences:\n{global_themes}")
    bullet_user: str = Field(default="- U:{theme}")
    bullet_bot: str = Field(default="- G:{theme}")


PROMPTS = ThemePrompts()

_LOCK = threading.Lock()
_LAST_TRIGGER_TIMES = {}


def snapshot_theme_cache(memory_index=None)->Dict:
    return _snapshot(memory_index)


def format_themes_for_prompt(mi,uid:str,spike:bool=False,k_user:int=12,k_global:int=8,mode:str="just_user")->str:
    if mi is not None and state_for(mi).managed:
        published = _snapshot(mi)
        ut = published['user_themes'].get(str(uid), []) if uid else []
        gt = published['global_themes']
    else:
        ut=get_user_themes(mi,uid) if uid else []
        gt=get_current_themes(mi)
    if spike:k_user*=2
    ut=ut[:k_user]
    gt=[t for t in gt if t not in ut][:k_global]
    if mode=="inline":return ", ".join(ut+gt)
    if mode=="tagged":return ", ".join([PROMPTS.tagged_user.format(theme=t) for t in ut]+[PROMPTS.tagged_bot.format(theme=t) for t in gt])
    if mode=="sections":return PROMPTS.sections.format(user_themes=", ".join(ut),global_themes=", ".join(gt))
    if mode=="just_user":return PROMPTS.just_user.format(user_themes=", ".join(ut))
    if mode=="just_global":return PROMPTS.just_global.format(global_themes=", ".join(gt))
    return "\n".join([*(PROMPTS.bullet_user.format(theme=t) for t in ut),*(PROMPTS.bullet_bot.format(theme=t) for t in gt)])


def _extract(texts, top_n=None, min_occ=None, allow_repeated_tokens=False):
    # Compatibility helper; production extraction uses the surviving index.
    postings = defaultdict(list)
    for mid, text in enumerate(texts):
        for word in tokens(text):
            postings[word].append(mid)
    rows = extract_scopes({'memories': texts, 'inverted_index': postings},
        config.attention.stop_words,
        config.attention.default_top_n if top_n is None else top_n,
        config.attention.default_min_occ if min_occ is None else min_occ)
    return [row['theme'] for row in rows[None]]


def _dynamic_triggers(base, mi=None, uid=None):
    return list(dict.fromkeys([*base, *get_themes(mi, uid)]))


def check_attention_triggers_fuzzy(content:str,persona_triggers:List[str],threshold:int=None,*,memory_index=None,top_n=None,cooldown=None,user_id:str=None)->bool:
    if threshold is None: threshold=config.attention.threshold
    if top_n is None: top_n=config.attention.default_top_n
    if cooldown is None: cooldown=config.attention.cooldown
    if not content:return False
    now=datetime.now(timezone.utc)
    # Cooldowns also belong to a particular agent/index, including shared UIDs.
    key = (id(memory_index), user_id)
    with _LOCK:
        last = _LAST_TRIGGER_TIMES.get(key)
    if last is not None and now-last < cooldown:return False
    triggers=_dynamic_triggers(persona_triggers,memory_index,user_id)
    cl=content.lower().strip();words=cl.split()
    if len(words)<4:return False
    for trig in triggers:
        if not trig:continue
        t=trig.lower().strip()
        if t in cl:
            with _LOCK:_LAST_TRIGGER_TIMES[key]=now
            return True
        tw=[w for w in t.split() if len(w)>=3]
        if not tw:continue
        scores=[max((fuzz.ratio(cw,twk) for cw in words),default=0) for twk in tw]
        if scores:
            cov=sum(1 for sc in scores if sc>=threshold)/len(tw)
            avg=sum(scores)/len(scores)
            mincov=0.5+0.5/len(tw)
            if cov>=mincov and avg>=threshold:
                with _LOCK:_LAST_TRIGGER_TIMES[key]=now
                return True
    return False

def get_current_themes(memory_index=None)->List[str]:
    return _themes(memory_index)


def get_user_themes(memory_index,user_id:str)->List[str]:
    return _themes(memory_index, user_id)


def get_themes(memory_index,user_id=None,include_global=True)->List[str]:
    if memory_index is not None and state_for(memory_index).managed:
        published = _snapshot(memory_index)
        g = published['global_themes'] if include_global else []
        u = published['user_themes'].get(str(user_id), []) if user_id else []
        return list(dict.fromkeys([*u, *g]))
    g=get_current_themes(memory_index) if include_global else []
    u=get_user_themes(memory_index,user_id) if memory_index is not None and user_id else []
    return list(dict.fromkeys([*u,*g]))


def active_triggers(persona_triggers,memory_index=None,user_id=None)->List[str]:
    return _dynamic_triggers(persona_triggers,memory_index,user_id)


def warm_theme_cache(memory_index)->int:
    return len(get_current_themes(memory_index))


def force_rebuild_theme_cache(memory_index)->List[str]:
    return _themes(memory_index, force=True)


def force_rebuild_user_theme_cache(memory_index,user_id)->List[str]:
    return _themes(memory_index, user_id, force=True)


def invalidate_global_cache(memory_index=None):
    if memory_index is not None:_invalidate(memory_index)
    else:invalidate_all()


def invalidate_user_cache(user_id, memory_index=None):
    if memory_index is not None:_invalidate(memory_index)
    else:invalidate_all()


def purge_theme_cache(memory_index,user_id=None):
    state = state_for(memory_index)
    _invalidate(memory_index, clear=True)
    with state.build_lock:
        cp,mp=paths_for(memory_index,user_id)
        for path in (cp,mp):
            if path is not None:path.unlink(missing_ok=True)
        checkpoint = checkpoint_path(memory_index)
        if checkpoint is not None:checkpoint.unlink(missing_ok=True)
        state.loaded = False
        state.pending_records = None
        state.document_cache, state.aggregates = {}, {}
        state.checkpoint_dirty = False


def theme_cache_info(memory_index=None,user_id=None)->Dict:
    return _info(memory_index,user_id)
