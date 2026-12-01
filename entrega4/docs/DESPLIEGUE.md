# Despliegue en el servidor (https://entrega4.yeison.stream)

La aplicación corre en el servidor de la casa con Docker y se publica con el túnel
de Cloudflare ya existente (`yeison-casa`, contenedor `tunel-yeison`), igual que
entrega1, entrega2 y entrega3. Convive con la tercera entrega: aquí los contenedores,
los volúmenes y la red se llaman `inventario4`.

```
iPhone / PC ──https──▶ Cloudflare ──túnel──▶ tunel-yeison ──▶ inventario4-app:8000 ──▶ inventario4-db
                                                              (API + página web + voz)   (PostgreSQL 17)
```

## Qué cambia respecto al computador de desarrollo

| | Desarrollo (portátil) | Servidor |
|---|---|---|
| Página web | Vite en `http://localhost:5180` | La sirve la misma API (frontend compilado) |
| Login | Desactivado (sin `ADMIN_CLAVE`) | **Obligatorio** |
| Cámara y micrófono | Los del navegador o los conectados al PC | **Solo los del dispositivo que abre la página** (celular o PC). Funcionan porque la página va por https |
| YOLO | GPU (RTX 3050) | CPU (más lento al entrenar; la detección en vivo funciona) |
| Voz | Parakeet y Piper en CPU | Igual, en un CPU más modesto (Ryzen 3 3200U): las respuestas tardan algo más |
| Datos | `datos/` y `modelos_voz/` del proyecto | Volúmenes de Docker `inventario4_datos`, `inventario4_modelos`, `inventario4_modelos-voz`, `inventario4_postgres` |

## Primera vez

1. En el servidor (por SSH):

   ```bash
   git clone https://github.com/Yeison10-bot/Computacional.git ~/Computacional   # si no existe
   git -C ~/Computacional pull --ff-only    # si ya existía (de la tercera entrega), para traer entrega4/
   bash ~/Computacional/entrega4/despliegue/desplegar.sh
   ```

   El script actualiza el código, crea `entrega4/.env` con contraseñas aleatorias **y muestra la
   contraseña del login** (usuario `admin`; guárdala), construye la imagen, baja los modelos de voz
   al volumen, inicia `inventario4-db` e `inventario4-app`, conecta el túnel a la red `inventario4-red`,
   agrega `entrega4.yeison.stream → http://inventario4-app:8000` al `config.yml` del túnel (con
   respaldo) y crea el registro DNS (o indica cómo crearlo a mano).

2. En el portátil, desde la carpeta `entrega4`, subir lo que no va en GitHub (copia de la base de
   datos, fotos, evidencias, último entrenamiento y `best.pt`):

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\despliegue\subir_datos.ps1
   ```

   La copia de la base solo se carga si la del servidor no tiene datos propios.

## Actualizar después de cambios

Commit y push en el portátil; en el servidor, `bash ~/Computacional/entrega4/despliegue/desplegar.sh`
(los datos se conservan). Si cambió el modelo o las fotos, volver a correr `subir_datos.ps1`.

## Tareas comunes

```bash
cd ~/Computacional/entrega4
docker compose logs -f app                  # ver qué pasa
docker compose restart app                  # reiniciar
nano .env && docker compose up -d           # cambiar la contraseña del login
docker exec inventario4-db pg_dump -U postgres inventario_cafeteria > respaldo_$(date +%F).sql   # respaldo
```

## Límites a tener en cuenta

- **Cloudflare acepta archivos de hasta 100 MB por subida**: los videos de captura deben ser cortos
  (≈ 1 minuto en 1080p «Más compatible»). La página avisa si se pasa.
- **El celular debe quedar con la página abierta y la pantalla encendida** mientras vigila la vitrina
  (la página pide al sistema que no apague la pantalla). Si se bloquea, el servidor detiene el
  monitoreo a los 8 s y hay que volver a iniciarlo.
- Solo una cámara a la vez vigila la vitrina (un monitoreo activo).
