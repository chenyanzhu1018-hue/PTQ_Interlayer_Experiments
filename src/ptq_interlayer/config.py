from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

import yaml


SUPPORTED_METHODS = ('fp16', 'rtn', 'gptq', 'gptaq', 'qronos')


@dataclass(frozen=True)
class RunSpec:
    method: str
    bit_width: int | None
    repetition: int

    @property
    def run_id(self):
        precision = 'fp16' if self.bit_width is None else f'w{self.bit_width}a16'
        return f'{self.method}_{precision}_r{self.repetition}'


@dataclass
class ExperimentConfig:
    source: Path
    raw: dict[str, Any]
    name: str
    output_dir: Path
    methods: list[str]
    bit_widths: list[int]
    repetitions: int = 1

    @classmethod
    def load(cls, path):
        source = Path(path).resolve()
        with source.open(encoding='utf-8') as stream:
            raw = yaml.safe_load(stream)
        experiment = raw['experiment']
        methods = list(experiment['methods'])
        unknown = sorted(set(methods) - set(SUPPORTED_METHODS))
        if unknown:
            raise ValueError(f'Unsupported methods: {unknown}')
        bits = [int(value) for value in experiment['bit_widths']]
        if any(value not in (2, 3, 4) for value in bits):
            raise ValueError('bit_widths must contain only 2, 3, or 4.')
        output = Path(experiment['output_dir'])
        if not output.is_absolute():
            output = source.parent.parent / output
        return cls(
            source=source,
            raw=raw,
            name=experiment['name'],
            output_dir=output.resolve(),
            methods=methods,
            bit_widths=bits,
            repetitions=int(experiment.get('repetitions', 1)))

    def runs(self):
        for repetition in range(self.repetitions):
            if 'fp16' in self.methods:
                yield RunSpec('fp16', None, repetition)
            for method in self.methods:
                if method == 'fp16':
                    continue
                for bit_width in self.bit_widths:
                    yield RunSpec(method, bit_width, repetition)
