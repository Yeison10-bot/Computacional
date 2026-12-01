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


def test_descarga_parakeet_solo_si_falta(tmp_path):
    llamadas = []
    kwargs = dict(carpeta=tmp_path, parakeet=True, descargar_whisper=lambda *a: None, descargar_voz=lambda *a: None,
                  descargar_parakeet=lambda destino: llamadas.append(destino))
    destino = tmp_path / "parakeet" / "tdt-0.6b-v3"
    assert descargar_modelos.descargar([], [], **kwargs) == {"parakeet/tdt-0.6b-v3": "descargado"}
    assert llamadas == [destino]
    destino.mkdir(parents=True)
    (destino / "vocab.txt").write_text("x")
    (destino / "encoder-model.int8.onnx").write_bytes(b"x")
    assert descargar_modelos.descargar([], [], **kwargs) == {"parakeet/tdt-0.6b-v3": "ya estaba"}
    assert len(llamadas) == 1


def test_sin_argumentos_descarga_el_motor_configurado(monkeypatch):
    pedidos = {}
    monkeypatch.setattr(descargar_modelos, "descargar",
                        lambda whisper, voces, parakeet=False: pedidos.update(w=whisper, p=parakeet) or {})
    monkeypatch.delenv("VOZ_STT_MOTOR", raising=False)
    monkeypatch.delenv("VOZ_STT_MODELO", raising=False)
    assert descargar_modelos.main([]) == 0 and pedidos == {"w": [], "p": True}
    monkeypatch.setenv("VOZ_STT_MOTOR", "faster-whisper")
    assert descargar_modelos.main([]) == 0 and pedidos == {"w": ["small"], "p": False}
