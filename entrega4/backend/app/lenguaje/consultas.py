"""Consultas a la base que alimentan las respuestas del asistente (solo lectura).

Devuelven listas y diccionarios simples, que es lo que entienden las funciones de respuestas.py.
"""

from datetime import date, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from ..models import Inventario, Movimiento, Producto


def productos_activos(bd: Session) -> list[dict]:
    filas = bd.scalars(select(Producto).options(joinedload(Producto.inventario))
                       .where(Producto.activo).order_by(Producto.clase_id)).all()
    return [{"id": p.id, "clase_id": p.clase_id, "categoria": p.categoria_yolo, "nombre": p.nombre,
             "precio": float(p.precio),
             "cantidad": p.inventario.cantidad if p.inventario else 0,
             "stock_minimo": p.inventario.stock_minimo if p.inventario else 0} for p in filas]


def _filtro_de_fechas(clave: str, dias: int | None):
    """Mismo criterio de días que /api/estadisticas: los últimos N días incluyen hoy."""
    dia = func.date(Movimiento.fecha_hora)
    hoy = date.today()
    if clave == "total":
        return []
    if clave == "ayer":
        return [dia == hoy - timedelta(days=1)]
    return [dia >= hoy - timedelta(days=(dias or 1) - 1)]


def ventas_del_periodo(bd: Session, periodo: dict | None) -> list[dict]:
    """Unidades e ingresos vendidos por producto activo en el periodo (hoy si no se indica)."""
    periodo = periodo or {"clave": "hoy", "dias": 1}
    ingreso = func.sum(Movimiento.cantidad * Movimiento.precio_unitario)
    por_producto = {pid: (int(u), float(i)) for pid, u, i in bd.execute(
        select(Movimiento.producto_id, func.sum(Movimiento.cantidad), ingreso)
        .where(Movimiento.tipo == "venta", *_filtro_de_fechas(periodo["clave"], periodo["dias"]))
        .group_by(Movimiento.producto_id)).all()}
    return [{"producto_id": p["id"], "nombre": p["nombre"], "categoria": p["categoria"],
             "unidades": por_producto.get(p["id"], (0, 0.0))[0],
             "ingresos": por_producto.get(p["id"], (0, 0.0))[1]} for p in productos_activos(bd)]


def ultimo_movimiento(bd: Session, producto_id: int | None = None) -> dict | None:
    """Último movimiento registrado (de un producto, si se indica), con los segundos transcurridos."""
    consulta = select(Movimiento).options(joinedload(Movimiento.producto))
    if producto_id:
        consulta = consulta.where(Movimiento.producto_id == producto_id)
    m = bd.scalars(consulta.order_by(Movimiento.fecha_hora.desc(), Movimiento.id.desc()).limit(1)).first()
    if m is None:
        return None
    fecha = m.fecha_hora
    ahora = datetime.now(fecha.tzinfo)  # con zona horaria en PostgreSQL; sin ella en SQLite de pruebas
    return {"tipo": m.tipo, "cantidad": m.cantidad, "nombre": m.producto.nombre,
            "hace_segundos": max(0, int((ahora - fecha).total_seconds()))}
