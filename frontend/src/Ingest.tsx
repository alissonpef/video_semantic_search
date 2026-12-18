import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { api, post } from "./api";
import type { IngestResponse } from "./api";
import { errorMessage, formatBytes } from "./format";
import type { Notify } from "./format";
import { Icon } from "./Icon";

export function Ingest({
  open,
  close,
  uploaded,
  notify,
}: {
  open: boolean;
  close: () => void;
  uploaded: (response: IngestResponse) => void;
  notify: Notify;
}) {
  const [youtubeEnabled, setYoutubeEnabled] = useState(false);
  const [youtube, setYoutube] = useState(false);
  const [file, setFile] = useState<File>();
  const [dragging, setDragging] = useState(false);
  const [cloud, setCloud] = useState(false);
  const [busy, setBusy] = useState(false);
  const panel = useRef<HTMLElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const request = new AbortController();
    api<{ youtube_enabled: boolean }>("/ui/config.json", {
      signal: request.signal,
    })
      .then((config) => setYoutubeEnabled(config.youtube_enabled))
      .catch(() => {});
    return () => request.abort();
  }, []);

  useEffect(() => {
    if (open)
      panel.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [open]);

  async function submit(
    event: FormEvent<HTMLFormElement>,
    request: (values: FormData) => Promise<IngestResponse>,
  ) {
    event.preventDefault();
    if (busy) return;
    const form = event.currentTarget;
    setBusy(true);
    notify("");
    try {
      const response = await request(new FormData(form));
      form.reset();
      if (form.id === "upload-form") {
        setFile(undefined);
        setCloud(false);
      }
      uploaded(response);
      close();
    } catch (error) {
      notify(errorMessage(error));
    } finally {
      setBusy(false);
    }
  }

  function upload(event: FormEvent<HTMLFormElement>) {
    return submit(event, (values) => {
      const title = String(values.get("title")).trim();
      const body = new FormData();
      if (file) body.set("file", file);
      body.set(
        "options",
        JSON.stringify({
          license: values.get("license"),
          cloud_vlm_allowed: cloud,
          title: title || undefined,
        }),
      );
      return api<IngestResponse>("/videos/upload", { method: "POST", body });
    });
  }

  function ingestYoutube(event: FormEvent<HTMLFormElement>) {
    return submit(event, (values) =>
      post<IngestResponse>("/videos/youtube", {
        url: String(values.get("url")).trim(),
        cloud_vlm_allowed: cloud,
      }),
    );
  }

  return (
    <section
      id="ingest-panel"
      className="panel ingest-panel"
      aria-label="Adicionar vídeo"
      hidden={!open}
      ref={panel}
    >
      <div className="panel-header">
        <div>
          <h2>Adicionar vídeo à biblioteca</h2>
          <p className="panel-sub">
            Indexação 100% local de quadros, fala, capítulos e objetos.
          </p>
        </div>
        <div className="panel-header-actions">
          <div
            id="ingest-tabs"
            className="segmented"
            role="tablist"
            aria-label="Fonte do vídeo"
            hidden={!youtubeEnabled}
          >
            <button
              id="tab-source-upload"
              className={`seg-btn${youtube ? "" : " active"}`}
              type="button"
              role="tab"
              aria-selected={!youtube}
              aria-controls="upload-form"
              onClick={() => setYoutube(false)}
            >
              Arquivo local
            </button>
            <button
              id="tab-source-youtube"
              className={`seg-btn${youtube ? " active" : ""}`}
              type="button"
              role="tab"
              aria-selected={youtube}
              aria-controls="youtube-form"
              onClick={() => setYoutube(true)}
            >
              YouTube
            </button>
          </div>
          <button
            id="close-ingest"
            className="icon-btn"
            type="button"
            aria-label="Fechar painel de envio"
            onClick={close}
          >
            <Icon name="close" />
          </button>
        </div>
      </div>
      <form
        id="upload-form"
        className="ingest-form"
        hidden={youtube}
        onSubmit={upload}
      >
        <label
          id="dropzone"
          className={`dropzone${file ? " has-file" : ""}${dragging ? " dragover" : ""}`}
          htmlFor="file"
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            if (event.dataTransfer.files.length && fileInput.current) {
              fileInput.current.files = event.dataTransfer.files;
              setFile(event.dataTransfer.files[0]);
            }
          }}
        >
          <input
            id="file"
            className="dropzone-input"
            ref={fileInput}
            type="file"
            accept=".mp4,.mov,.mkv,video/*"
            required
            onChange={(event) => setFile(event.target.files?.[0])}
          />
          <span className="dropzone-icon">
            <Icon name="upload" size={24} />
          </span>
          <span id="dropzone-title" className="dropzone-title">
            {file?.name ?? "Arraste um vídeo aqui ou clique para selecionar"}
          </span>
          <span id="dropzone-sub" className="dropzone-sub">
            {file
              ? `${formatBytes(file.size)} — clique ou solte outro arquivo para trocar`
              : "Formatos aceitos: .mp4, .mov, .mkv"}
          </span>
        </label>
        <div className="form-grid">
          <label className="field">
            <span>Título (opcional)</span>
            <input
              id="title"
              name="title"
              type="text"
              placeholder="Ex.: Aula 04 — Otimização e taxa de aprendizado"
              maxLength={200}
            />
          </label>
          <label className="field">
            <span>Licença</span>
            <select id="license" name="license" defaultValue="unknown">
              <option value="own">Própria</option>
              <option value="unknown">Desconhecida</option>
              <option value="pexels">Pexels</option>
              <option value="cc-by">CC BY</option>
              <option value="cc-by-sa">CC BY-SA</option>
            </select>
          </label>
        </div>
        <div
          id="privacy-box"
          className={`privacy-box${cloud ? " cloud-on" : ""}`}
        >
          <label className="check">
            <input
              id="cloud"
              type="checkbox"
              checked={cloud}
              onChange={(event) => setCloud(event.target.checked)}
            />
            <span>
              Permitir enviar quadros deste vídeo a um serviço em nuvem (Google
              Gemini)
            </span>
          </label>
          <p id="cloud-warning" className="privacy-note">
            Desmarcado (padrão): todo o processamento fica nesta máquina.
            Marcado: quadros deste vídeo poderão ser enviados ao Google Gemini
            (plano gratuito), e o Google pode usá-los para melhorar seus
            produtos. Não marque para conteúdo privado.
          </p>
        </div>
        <div className="form-footer">
          <button className="btn btn-primary" type="submit" disabled={busy}>
            Enviar e indexar
          </button>
        </div>
      </form>
      <form
        id="youtube-form"
        className="ingest-form"
        hidden={!youtube}
        onSubmit={ingestYoutube}
      >
        <label className="field">
          <span>URL de um vídeo do YouTube</span>
          <input
            id="youtube-url"
            name="url"
            type="url"
            placeholder="https://www.youtube.com/watch?v=…"
            required
          />
        </label>
        <p className="privacy-note">
          Use apenas vídeos próprios ou com permissão. Playlists e canais não
          são aceitos.
        </p>
        <div className="form-footer">
          <button className="btn btn-primary" type="submit" disabled={busy}>
            Baixar e indexar
          </button>
        </div>
      </form>
    </section>
  );
}
