"""Script de descarga previa de modelos (con descargadores falsos: sin red)."""

from backend.app.voz import descargar_modelos


def test_descarga_solo_lo_que_falta(tmp_path):
    (tmp_path / "whisper" / "small").mkdir(parents=True)
    (tmp_path / "whisper" / "small" / "model.bin").write_bytes(b"x")
    llamadas = []
    resumen = descargar_modelos.descargar(
        ["small", "base"], ["es_MX-claude-high"], carpeta=tmp_path,
        descargar_whisper=lambda tam, destino: llamadas.append(("w", tam, destino)),
        descargar_voz=lambda voz, destino: llamadas.append(("v", voz, destino)))
    assert llamadas == [("w", "base", tmp_path / "whisper" / "base"),
                        ("v", "es_MX-claude-high", tmp_path / "piper")]
    assert resumen == {"whisper/small": "ya estaba", "whisper/base": "descargado", "piper/es_MX-claude-high": "descargado"}


def test_modelo_desconocido_se_rechaza_antes_de_descargar(tmp_path):
    import pytest
    from backend.app.voz import errores
    with pytest.raises(errores.ModeloDesconocido):
        descargar_modelos.descargar(["gigante"], [], carpeta=tmp_path, descargar_whisper=lambda *a: None,
                                    descargar_voz=lambda *a: None)
    with pytest.raises(errores.ModeloDesconocido):
        descargar_modelos.descargar([], ["../x"], carpeta=tmp_path, descargar_whisper=lambda *a: None,
                                    descargar_voz=lambda *a: None)
