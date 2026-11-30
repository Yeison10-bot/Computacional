"""Errores propios de los servicios de voz; el router los traduce a códigos HTTP."""


class ModeloDesconocido(ValueError):
    """El motor o el modelo pedido no existe en el registro (se rechaza antes de tocar el disco)."""


class ModeloNoDisponible(RuntimeError):
    """El modelo existe pero sus archivos no están en el equipo y no se pueden descargar."""


class BibliotecaNoInstalada(ModeloNoDisponible):
    """Falta la biblioteca (opcional) de un motor; el mensaje indica cómo instalarla."""
