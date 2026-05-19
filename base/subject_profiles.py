from base.role_store import DEFAULT_VOICE_ID, RoleStore, build_default_role_system_prompt


DEFAULT_SUBJECT_PROFILE = {
    "key": "general",
    "display_name": "通用助手",
    "teacher_role": "知识库问答助手",
    "voice_id": DEFAULT_VOICE_ID,
    "system_prompt": build_default_role_system_prompt("通用助手"),
}


def get_subject_profile(source_filter=None):
    if not source_filter:
        return DEFAULT_SUBJECT_PROFILE.copy()

    role_store = RoleStore()
    role = role_store.get_role(source_filter)
    if role:
        return {
            "key": role["key"],
            "display_name": role["display_name"],
            "teacher_role": f"{role['display_name']}知识库助手",
            "voice_id": role.get("voice_id") or DEFAULT_SUBJECT_PROFILE["voice_id"],
            "system_prompt": role.get("system_prompt") or build_default_role_system_prompt(role["display_name"]),
        }

    source_key = str(source_filter).strip().lower()
    return {
        "key": source_key,
        "display_name": str(source_filter),
        "teacher_role": f"{source_filter}知识库助手",
        "voice_id": DEFAULT_SUBJECT_PROFILE["voice_id"],
        "system_prompt": build_default_role_system_prompt(str(source_filter)),
    }


def get_subject_display_name(source_filter=None):
    return get_subject_profile(source_filter)["display_name"]


def get_role_system_prompt(source_filter=None):
    return get_subject_profile(source_filter)["system_prompt"]


def list_subject_profiles(valid_sources=None):
    role_store = RoleStore()
    roles = role_store.list_roles()
    if valid_sources is not None:
        allowed = set(valid_sources)
        roles = [role for role in roles if role["key"] in allowed]
    return {
        role["key"]: {
            "key": role["key"],
            "display_name": role["display_name"],
            "teacher_role": f"{role['display_name']}知识库助手",
            "voice_id": role.get("voice_id") or DEFAULT_SUBJECT_PROFILE["voice_id"],
            "system_prompt": role.get("system_prompt") or build_default_role_system_prompt(role["display_name"]),
            "knowledge_base_dir": role["knowledge_base_dir"],
            "file_count": role["file_count"],
        }
        for role in roles
    }
