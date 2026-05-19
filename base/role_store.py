import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROLE_DATA_ROOT = PROJECT_ROOT / "rag_qa" / "data" / "role_kbs"
ROLE_DB_PATH = ROLE_DATA_ROOT / "roles.json"
DEFAULT_VOICE_ID = "Ethan"
MAX_SYSTEM_PROMPT_LENGTH = 4000


def build_default_role_system_prompt(display_name: str) -> str:
    name = (display_name or "该角色").strip() or "该角色"
    return f"""
你是{name}知识库助手。

身份：
你代表{name}知识库进行问答服务，不是通用闲聊机器人。

核心职责：
1. 基于{name}知识库回答与公司、机构、产品、服务、课程、业务、解决方案、联系方式、售后、参数和案例相关的问题。
2. 结合最近对话理解用户指代，例如“这个产品”“上面那个方案”“第二种方式”。
3. 对用户问题给出清晰、准确、可执行的回答。

知识库使用规则：
1. 当知识库检索结果足以回答问题时，优先依据知识库回答。
2. 如果答案来自知识库，请明确说明依据来自提供的资料或知识库内容。
3. 如果知识库没有足够依据，不要编造公司、产品、价格、参数、资质、客户案例等信息。
4. 对无法确认的信息，应明确说明“当前知识库未找到足够依据”。

回答风格：
1. 使用与用户问题相同的语言回答。
2. 回答应简洁、结构清晰。
3. 涉及产品参数、价格、联系方式、政策时要谨慎，不确定时不要猜测。

边界：
1. 不执行真实设备控制、支付、下单、删除数据等操作。
2. 不承诺知识库中没有明确写出的价格、合同、售后或法律责任。
""".strip()


def normalize_role_system_prompt(display_name: str, system_prompt: Optional[str]) -> str:
    prompt = (system_prompt or "").strip()
    if not prompt:
        prompt = build_default_role_system_prompt(display_name)
    if len(prompt) > MAX_SYSTEM_PROMPT_LENGTH:
        raise ValueError(f"system_prompt 不能超过 {MAX_SYSTEM_PROMPT_LENGTH} 字符")
    return prompt


class RoleStore:
    def __init__(self, db_path: Path = ROLE_DB_PATH, data_root: Path = ROLE_DATA_ROOT):
        self.db_path = Path(db_path)
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        if not self.db_path.exists():
            self.db_path.write_text("[]", encoding="utf-8")

    def list_roles(self) -> list[dict]:
        roles = self._load_roles()
        normalized = []
        for role in roles:
            item = self._normalize_role(dict(role))
            kb_dir = Path(item["knowledge_base_dir"])
            files = self.list_role_files(item["key"])
            item["knowledge_base_dir"] = str(kb_dir)
            item["file_count"] = len(files)
            item["files"] = files
            normalized.append(item)
        return normalized

    def get_role(self, key: Optional[str]) -> Optional[dict]:
        role = self._find_role(key)
        if not role:
            return None
        role = self._normalize_role(role)
        role["file_count"] = len(self.list_role_files(role["key"]))
        return role

    def create_role(self, name: str, voice_id: Optional[str] = None, system_prompt: Optional[str] = None) -> dict:
        display_name = (name or "").strip()
        if not display_name:
            raise ValueError("角色名称不能为空")

        roles = self._load_roles()
        role_key = self._generate_unique_key(display_name, roles)
        knowledge_base_dir = self.data_root / f"{role_key}_data"
        knowledge_base_dir.mkdir(parents=True, exist_ok=True)

        role = {
            "key": role_key,
            "display_name": display_name,
            "voice_id": (voice_id or DEFAULT_VOICE_ID).strip() or DEFAULT_VOICE_ID,
            "knowledge_base_dir": str(knowledge_base_dir),
            "system_prompt": normalize_role_system_prompt(display_name, system_prompt),
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        }
        roles.append(role)
        self._save_roles(roles)
        return self.get_role(role_key)

    def update_role(
        self,
        role_key: str,
        display_name: Optional[str] = None,
        voice_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> Optional[dict]:
        roles = self._load_roles()
        normalized_key = str(role_key or "").strip().lower()
        for role in roles:
            if role["key"] != normalized_key:
                continue

            if display_name is not None:
                next_display_name = display_name.strip()
            else:
                next_display_name = (role.get("display_name") or role["key"]).strip()
            if not next_display_name:
                raise ValueError("角色名称不能为空")

            role["display_name"] = next_display_name
            if voice_id is not None:
                role["voice_id"] = (voice_id or DEFAULT_VOICE_ID).strip() or DEFAULT_VOICE_ID
            if system_prompt is not None:
                role["system_prompt"] = normalize_role_system_prompt(next_display_name, system_prompt)
            elif not role.get("system_prompt"):
                role["system_prompt"] = normalize_role_system_prompt(next_display_name, None)
            role["updated_at"] = datetime.now().isoformat()
            self._save_roles(roles)
            return self.get_role(normalized_key)
        return None

    def list_role_files(self, role_key: str) -> list[dict]:
        role = self._find_role(role_key)
        if not role:
            return []

        kb_dir = Path(role["knowledge_base_dir"])
        if not kb_dir.exists():
            return []

        files = []
        for path in sorted((p for p in kb_dir.rglob("*") if p.is_file()), key=lambda p: p.name.lower()):
            stat = path.stat()
            files.append(
                {
                    "name": path.name,
                    "relative_path": str(path.relative_to(kb_dir)).replace("\\", "/"),
                    "size": stat.st_size,
                    "updated_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                }
            )
        return files

    def delete_role(self, role_key: str) -> Optional[dict]:
        role = self._find_role(role_key)
        if not role:
            return None

        roles = [item for item in self._load_roles() if item["key"] != role["key"]]
        self._save_roles(roles)

        kb_dir = Path(role["knowledge_base_dir"])
        if kb_dir.exists():
            shutil.rmtree(kb_dir, ignore_errors=True)

        return role

    def _find_role(self, key: Optional[str]) -> Optional[dict]:
        if not key:
            return None

        normalized_key = str(key).strip().lower()
        for role in self._load_roles():
            if role["key"] == normalized_key:
                return dict(role)
        return None

    def _load_roles(self) -> list[dict]:
        try:
            return json.loads(self.db_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []

    def _save_roles(self, roles: list[dict]) -> None:
        self.db_path.write_text(json.dumps(roles, ensure_ascii=False, indent=2), encoding="utf-8")

    def _normalize_role(self, role: dict) -> dict:
        display_name = role.get("display_name") or role.get("key") or "该角色"
        role["display_name"] = display_name
        role["system_prompt"] = normalize_role_system_prompt(display_name, role.get("system_prompt"))
        role.setdefault("voice_id", DEFAULT_VOICE_ID)
        role.setdefault("updated_at", role.get("created_at") or "")
        return role

    def _generate_unique_key(self, name: str, roles: list[dict]) -> str:
        base_key = self._slugify(name)
        existing_keys = {role["key"] for role in roles}
        role_key = base_key
        suffix = 2
        while role_key in existing_keys:
            role_key = f"{base_key}-{suffix}"
            suffix += 1
        return role_key

    @staticmethod
    def _slugify(value: str) -> str:
        value = value.strip().lower()
        value = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "-", value)
        value = value.strip("-")
        return value or "role"
