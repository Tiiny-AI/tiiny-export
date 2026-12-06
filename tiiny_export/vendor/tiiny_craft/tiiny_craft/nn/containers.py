"""Ordered, named module declarations without checkpoint materialization."""

from collections.abc import Iterable, Iterator

from .module import Module


class ModuleList(Module):
    """Give each child a numeric path, optionally rooted at a checkpoint namespace."""

    def __init__(self, modules: Iterable[Module], *, checkpoint: str | None = None) -> None:
        if checkpoint is not None and (
            not isinstance(checkpoint, str) or not checkpoint or any(not part for part in checkpoint.split("."))
        ):
            raise ValueError("checkpoint must be a nonempty dot-separated path")
        children = tuple(modules)
        if any(not isinstance(module, Module) for module in children):
            raise TypeError("ModuleList entries must be craft modules")
        if len({id(module) for module in children}) != len(children):
            raise ValueError("ModuleList entries must be distinct module declarations")
        self._checkpoint = checkpoint
        self._length = len(children)
        for index, module in enumerate(children):
            setattr(self, str(index), module)

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[Module]:
        return (getattr(self, str(index)) for index in range(len(self)))

    def __getitem__(self, index: int | slice) -> Module | tuple[Module, ...]:
        if isinstance(index, slice):
            return tuple(self)[index]
        if type(index) is not int:
            raise TypeError("ModuleList index must be an integer or slice")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("ModuleList index out of range")
        return getattr(self, str(index))
