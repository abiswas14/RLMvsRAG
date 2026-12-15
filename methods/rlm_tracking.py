"""Track validated source spans through explicit evidence helpers and SDK prompt truncation."""
import ast
from dataclasses import dataclass
import json
import re
import secrets

from llm_client import RunError


class ProvenanceError(RunError):
    """An outbound value cannot be verified as an explicit source excerpt."""


class InspectionError(RunError):
    """Discard invalid display output and let the model correct its inspection code."""


@dataclass(frozen=True)
class SourceSpan:
    passage_id: str
    field: str
    start: int
    end: int
    text: str


TRACKING_INSTRUCTIONS = """
Project evidence protocol: inspect context locally with Python. To send evidence,
use excerpt(id, field='text', start=0, end=None), compose(*parts), and show(*parts).
At the root, show(context) describes the corpus structure without exposing passages.
Example: show(compose('Evidence: ', excerpt('p1', start=10, end=80))).
llm_query(compose('Summarize: ', excerpt('p1'))) and rlm_query('Summarize',
compose(excerpt('p1'))) use the same protocol; batched helpers accept these values.
Literal text must be a string literal in your current code or an unchanged model
response. Use show instead of print. Do not send computed raw corpus strings,
exception text, or variable names. Set answer['content'] to an approved literal,
unchanged model response, or compose/excerpt descriptor. Use passage_ids(ids) to
show computed search-hit IDs without exposing content. Local searches alone
expose no passages. Slices use character offsets: 0 <= start <= end <= length.
""".strip()


class PassageTracker:
    """Share one fresh tracker across backend and runtime, using source descriptors for evidence."""
    def __init__(self, passages):
        self.passages = {}
        for passage in passages:
            if (not isinstance(passage, dict) or
                    any(not isinstance(passage.get(k), str) for k in ('id', 'title', 'text')) or
                    not passage['id'] or passage['id'] in self.passages):
                raise ValueError('Passages require unique nonempty IDs and string title/text')
            self.passages[passage['id']] = {k: passage[k] for k in ('id', 'title', 'text')}
        self._nonce = secrets.token_hex(16)
        self._spans = {}
        self._approved = {'', '\n', ' '}
        self._backend = None
        self._started = False
        self.request_spans = []

    def bind(self, backend):
        if self._backend is not None and self._backend is not backend:
            raise ValueError('A tracker belongs to exactly one shared run')
        self._backend = backend

    def fail(self, message):
        error = ProvenanceError(message)
        if self._backend is not None:
            self._backend.run.error_type = 'provenance'
            self._backend.run.error = message
            self._backend._failure = error
        raise error

    def start_question(self):
        if self._started:
            self.fail('Use a fresh tracker and GeminiRun for each question')
        self._started = True

    def approve(self, text):
        if isinstance(text, str):
            self._approved.add(text)

    def code_literals(self, code):
        # Parse only; never evaluate container/model code on the host.
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            self.fail('Tracked code must parse before execution')
        return {node.value for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)}

    def _charge(self, size, budget):
        if size > budget[0]:
            self.fail('Tracked output exceeds the character limit')
        budget[0] -= size

    def render(self, value, literals=frozenset(), *, depth=0, budget=None, inspection=False):
        """Validate an untrusted JSON descriptor and reconstruct it on the host."""
        def reject(message):
            if inspection:
                raise InspectionError(message)
            self.fail(message)

        if budget is None:
            budget = [1024 * 1024]
        if depth > 32:
            self.fail('Tracked composition is too deeply nested')
        if isinstance(value, str):
            if value not in self._approved and value not in literals:
                reject("Untracked text; use show(excerpt(p['id'], field='title')) for titles or show(excerpt(p['id'])) for text")
            self._charge(len(value), budget)
            return value
        if not isinstance(value, dict):
            reject('Expected an approved literal or tracked descriptor')
        if set(value) == {'question', 'passages'}:
            if not isinstance(value['question'], str) or value['passages'] != list(self.passages.values()):
                reject('Root inspection must match the supplied corpus')
            text = (f"context['passages'] is a list of {len(self.passages)} dictionaries with "
                    "'id', 'title', and 'text' fields; context['question'] is the question. "
                    "Search p['title'] and p['text'] locally, then show(excerpt(p['id'])) for selected passages.")
            self._charge(len(text), budget)
            return text
        if set(value) == {'parts'} and isinstance(value['parts'], list):
            text = ''.join(self.render(part, literals, depth=depth + 1, budget=budget,
                                       inspection=inspection) for part in value['parts'])
            self.approve(text)
            return text
        if set(value) == {'ids'} and isinstance(value['ids'], list):
            if any(not isinstance(pid, str) or pid not in self.passages for pid in value['ids']):
                reject('Unknown passage ID in metadata')
            ids = list(dict.fromkeys(value['ids']))
            self._charge(sum(len(json.dumps(pid, ensure_ascii=False)) + 2 for pid in ids) + 2, budget)
            return json.dumps(ids, ensure_ascii=False)
        if set(value) != {'id', 'field', 'start', 'end'}:
            reject('Malformed source descriptor; use excerpt(id) or compose(*parts)')
        pid, field, start, end = (value[k] for k in ('id', 'field', 'start', 'end'))
        if not isinstance(pid, str) or pid not in self.passages or field not in ('title', 'text'):
            reject('Unknown passage ID or source field')
        source = self.passages[pid][field]
        end = len(source) if end is None else end
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(source):
            reject('Source offsets must be within the passage length; omit end to read the full passage')
        if start == end:
            return ''
        token = f'{self._nonce}:{len(self._spans)}'
        prefix = f'[Passage {pid} {field} {start}:{end}]⟦RLM:{token}⟧'
        suffix = f'⟦END:{token}⟧'
        self._charge(len(prefix) + end - start + len(suffix), budget)
        span = SourceSpan(pid, field, start, end, source[start:end])
        self._spans[token] = span
        text = prefix + span.text + suffix
        self.approve(text)
        return text

    def result(self, frame, literals):
        """Replace output placeholders before SDK formatting/truncation."""
        if frame.get('stderr'):
            raise InspectionError('Python execution failed; check your code and passage bounds, then retry with show/excerpt')
        displays = frame.get('displays')
        if not isinstance(displays, list):
            self.fail('Missing tracked display descriptors')
        stdout = frame['stdout']
        cursor, output = 0, []
        budget = [1024 * 1024]
        for match in re.finditer(r'\x1eDISPLAY:(\d+)\x1f\n', stdout):
            if match.start() != cursor:
                raise InspectionError('Raw stdout was discarded; remove print and use show(excerpt(id)) or show(passage_ids(ids))')
            index = int(match.group(1))
            if index >= len(displays):
                self.fail('Unknown display reference')
            self._charge(1, budget)
            output.append(self.render(displays[index], literals, budget=budget, inspection=True) + '\n')
            cursor = match.end()
        if cursor != len(stdout):
            raise InspectionError('Raw stdout was discarded; remove print and use show(excerpt(id)) or show(passage_ids(ids))')
        final = frame.get('final_answer')
        return ''.join(output), self.render(final, literals, budget=budget) if final is not None else None

    @staticmethod
    def _strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            for item in value:
                yield from PassageTracker._strings(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from PassageTracker._strings(item)

    def __call__(self, prompt):
        """Resolve registered spans after truncation, counting only retained source characters."""
        try:
            value = json.loads(prompt)
        except ValueError:
            value = prompt
        ids, spans = {}, {}
        self.request_spans = []
        for text in self._strings(value):
            for match in re.finditer(r'⟦RLM:([^⟧]*)⟧', text):
                token = match.group(1)
                span = self._spans.get(token)
                if span is None:
                    self.fail('Unknown or forged provenance marker')
                rest = text[match.end():]
                closing = f'⟦END:{token}⟧'
                if rest.startswith(span.text + closing):
                    length = len(span.text)
                else:
                    # Exclude the SDK truncation suffix, which can resemble source text.
                    length = None
                    for cut in re.finditer(r'\.\.\. \+ \[\d+ chars\.\.\.\](?=$|\n\nREPL output \(block \d+\):)', rest):
                        prefix = rest[:cut.start()]
                        if (span.text + closing).startswith(prefix):
                            length = min(len(prefix), len(span.text))
                    if length is None:
                        self.fail('Altered provenance payload')
                if length:
                    ids[span.passage_id] = None
                    key = (span.passage_id, span.field, span.start, span.start + length)
                    spans[key] = dict(id=span.passage_id, field=span.field,
                                      start=span.start, end=span.start + length)
        self.request_spans = list(spans.values())
        return list(ids)
