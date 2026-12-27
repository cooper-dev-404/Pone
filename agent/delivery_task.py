"""单稿交付的会话检查点。磁盘任务可持久化，实时画布只在当前服务内恢复，不保存审批或模型响应。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import secrets
from typing import Any

from .context_opt import compact_json
from .engine_backend import source_revision
from .task_plan import Goal, TaskPlan
from .turn_harness import TurnReview, _document_key, verified_outputs


def wants_resume(text: str, context: dict[str, Any]) -> bool:
    if 'resume_task' in context:
        return context['resume_task'] is True
    return bool(re.fullmatch(
        r'(?:请)?(?:继续|接着|重试|恢复)(?:上次的?任务|任务|抠图|完成|处理|导出|出图|交付|执行)?[吧。！!]*|resume',
        text.strip(), re.I,
    ))


def revision(path: str) -> list[int] | None:
    try:
        return list(source_revision(Path(path)))
    except OSError:
        return None


def action_key(tool: str, args: dict[str, Any]) -> str:
    # 调用 ID、纠错引用及路径拼写会变。工作稿由任务单独绑定。
    params = {k: v for k, v in args.items() if k not in ('retry_of', 'document_path', 'sources')}
    for key in ('output_path', 'output_dir', 'recipe_path'):
        if params.get(key):
            params[key] = _document_key(params[key])
    return hashlib.sha256(compact_json([tool, params]).encode()).hexdigest()


@dataclass
class DeliveryTask:
    document: str
    version: list[Any]
    goal: str
    export_requested: bool = True
    live: bool = False
    task_id: str = field(default_factory=lambda: secrets.token_hex(8))
    in_flight: str = ''
    require_text_edit: bool = False
    requested_count: int | None = None
    protect_text: bool = False
    generated: bool = False
    goals: list[dict[str, Any]] = field(default_factory=list)
    auto_layout: bool = False
    observation_error: str | None = None
    edited: bool = False
    failed_output: str | None = None
    failures: list[list[str]] = field(default_factory=list)
    failed_targets: dict[str, Any] = field(default_factory=dict)
    warnings: list[list[Any]] = field(default_factory=list)
    actions: dict[str, str] = field(default_factory=dict)
    delivery_dir: str = ''
    delivery_key: str = ''
    export_options: dict[str, Any] = field(default_factory=dict)
    export_deferred: bool = False
    export_failed: bool = False
    refused_layout: dict[str, list] = field(default_factory=dict)
    receipt_version: list[int] | None = None
    output_versions: dict[str, list[int]] = field(default_factory=dict)

    @classmethod
    def start(cls, path: str | None, goal: str, review: TurnReview, protect: bool) -> DeliveryTask | None:
        if not path or not (review.export_requested or review.plan.auto_layout or len(review.plan.goals) > 1
                            or any(g.tool == 'semantic_matte' for g in review.plan.goals)):
            return None
        doc = _document_key(path)
        version = revision(doc)
        if not version or not Path(doc).is_file():
            return None
        return cls(doc, version, goal[:801], export_requested=review.export_requested, require_text_edit=review.require_text_edit,
                   requested_count=review.requested_count, protect_text=protect,
                   goals=[asdict(g) for g in review.plan.goals], auto_layout=review.plan.auto_layout)

    def serialize(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> dict[str, Any]:
        return {
            'task_id': self.task_id, 'document': self.document, 'goal': self.goal,
            'committed': sorted(set(self.actions.values())), 'delivery_dir': self.delivery_dir or None,
            'in_flight': self.in_flight or None, 'requested_count': self.requested_count,
            'export_requested': self.export_requested,
        }

    def conflict(self, live_version: list[Any] | None = None) -> str | None:
        if self.in_flight:
            return f'上次 {self.in_flight} 的执行结果未确认。请先核对稿件和交付目录，再明确发起新任务。'
        if self.live:
            if not live_version or live_version != self.version:
                return '实时画布或版本已变化，不能继续旧任务。请核对后重新发起。'
            return None
        if revision(self.document) != self.version:
            return '原稿已改变或不可用。已暂停恢复，请核对当前版本后重新说明要完成的操作。'
        return None

    def matches(self, tool: str, args: dict[str, Any]) -> bool:
        if self.live and not args.get('document_path') and not args.get('sources'):
            return True
        if tool == 'batch_export':
            sources = args.get('sources')
            return isinstance(sources, list) and len(sources) == 1 and _document_key(sources[0]) == self.document
        return _document_key(args.get('document_path')) == self.document

    def allows_resume(self, tool: str, args: dict[str, Any]) -> bool:
        if not self.matches(tool, args):
            return False
        output = args.get('output_path')
        if self.failed_output:
            return bool(output and _document_key(output) == _document_key(self.failed_output))
        if tool == 'batch_export' and args.get('output_dir') and self.export_options.get('output_dir'):
            return _document_key(args['output_dir']) == _document_key(self.export_options['output_dir'])
        return not output or _document_key(output) == self.document

    def refresh_receipt(self, review: TurnReview) -> bool:
        sources = (self.document,)
        receipt = self.receipt()
        if receipt is None:
            review.delivered.pop(sources, None)
            return False
        review.delivered[sources] = receipt
        return True

    def save_review(self, review: TurnReview, failed_output: str | None) -> None:
        self.goals = [asdict(g) for g in review.plan.goals]
        self.edited = self.document in review.edited_text
        self.observation_error = review.observation_error
        self.failed_output = failed_output
        self.export_deferred = (self.document,) in review.deferred_exports
        self.export_failed = (self.document,) in review.failed_exports
        self.refused_layout = {cid: [list(key), text] for cid, (key, text) in review.refused_layout.items()
                               if key in review.failures}
        self.warnings = [[layer, warning] for (doc, layer), warning in review.warnings.items()
                         if doc == self.document]
        self.failures = [[*key, error] for key, error in review.failures.items()]
        self.failed_targets = {cid: pair for cid, pair in review.failed_targets.items()
                               if pair[0] in review.failures}

    def _output_paths(self, manifest: Any) -> set[str]:
        """单稿清单只允许引用本交付目录下的不同文件。"""
        paths = set()
        try:
            doc, = manifest['documents']
            if doc['source'] != Path(self.document).name:
                return set()
            folder = Path(self.delivery_dir).resolve(strict=True)
            for item in doc['outputs']:
                path = (folder / item['file']).resolve(strict=True)
                if not path.is_relative_to(folder) or str(path) in paths:
                    return set()
                paths.add(str(path))
        except (OSError, RuntimeError, KeyError, TypeError, ValueError):
            return set()
        return paths

    def committed(self, tool: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        key = action_key(tool, args)
        if tool == 'batch_export':
            self.delivery_dir = str(result.get('delivery_dir') or '')
            self.delivery_key = key
            self.receipt_version = revision(str(Path(self.delivery_dir) / '交付清单.json'))
            paths = self._output_paths(result.get('manifest')) if self.delivery_dir else set()
            self.output_versions = {path: revision(path) or [] for path in paths}
            return
        if result.get('engine_used') == 'api':
            self.generated = True
        if not self.live:
            if result.get('output'):
                self.document = _document_key(result['output'])
            self.version = revision(self.document) or []
        self.delivery_dir = self.delivery_key = ''
        self.output_versions.clear()
        if tool == 'snapshot_undo':
            self.actions.clear()
        else:
            self.actions[key] = tool
            if tool == 'edit_text_layer' and type(result.get('layer_id')) is int:
                # 重试时模型常将名称换成回读到的 ID。只接受这次写入解析出的同一个 ID。
                self.actions[action_key(tool, {**args, 'layer': result['layer_id']})] = tool

    def receipt(self) -> dict[str, Any] | None:
        if not self.delivery_dir or not self.receipt_version or not self.output_versions:
            return None
        manifest = Path(self.delivery_dir) / '交付清单.json'
        if revision(str(manifest)) != self.receipt_version:
            return None
        if any(revision(path) != ver for path, ver in self.output_versions.items()):
            return None
        try:
            result = {'delivery_dir': self.delivery_dir, 'manifest': json.loads(manifest.read_text('utf-8'))}
        except (OSError, ValueError):
            return None
        counts = {self.requested_count} if self.requested_count is not None else set()
        if self._output_paths(result['manifest']) != self.output_versions.keys():
            return None
        if verified_outputs(result, counts) != len(self.output_versions):
            return None
        return result

    def restore(self, review: TurnReview) -> str:
        review.plan = TaskPlan(self.document, [Goal(**g) for g in self.goals], self.auto_layout)
        review.export_requested = self.export_requested
        review.requested_count = self.requested_count
        review.require_text_edit = self.require_text_edit
        review.performed.update(self.actions.values())
        review.observation_error = self.observation_error
        if self.edited:
            review.edited_text.add(self.document)
        review.warnings.update({(self.document, layer): message for layer, message in self.warnings})
        review.failures.update({(doc, tool, ref): error for doc, tool, ref, error in self.failures})
        review.failed_targets.update({cid: (tuple(key), text) for cid, (key, text) in self.failed_targets.items()})
        if self.export_failed:
            review.failed_exports.add((self.document,))
            review.exports[(self.document,)] = '上次导出结果未核实，请检查交付目录。'
        if self.export_deferred:
            review.deferred_exports.add((self.document,))
        review.refused_layout.update({cid: (tuple(key), text) for cid, (key, text) in self.refused_layout.items()})
        verified = self.refresh_receipt(review)
        data = self.summary()
        data['delivery_dir'] = self.delivery_dir if verified else None
        data['issues'] = review.issues()[:5]
        data['failed_output'] = self.failed_output
        data['export_options'] = self.export_options
        data['failed_targets'] = {cid: key[2] for cid, (key, _) in list(self.failed_targets.items())[:5]}
        guidance = '已有有效目录时直接汇报。' if self.export_requested else '原任务未要求导出，请勿调用 batch_export。'
        return '恢复先前交付任务，以下是历史记录。已提交的修改不要重放。' + guidance + compact_json(data)
