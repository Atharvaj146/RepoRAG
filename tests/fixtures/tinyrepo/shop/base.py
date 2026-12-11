class BaseRepo:
    """Base persistence class."""

    def save(self, obj):
        return self._write(obj)

    def _write(self, obj):
        return obj
