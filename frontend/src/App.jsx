import { useMemo, useState } from 'react'
import BackgroundObjectSelector from './components/BackgroundObjectSelector'
import ImagePolygonSelector from './components/ImagePolygonSelector'
import PlacementCanvas from './components/PlacementCanvas'
import { analyzeBackground, composeScene, imageUrl, selectForeground, uploadImage } from './lib/api'

const initialStatus = 'Upload a foreground image to begin the pipeline.'
const placementModes = ['behind', 'front', 'inside']

function formatError(error, fallback) {
  return error instanceof Error ? error.message : fallback
}

export default function App() {
  const [status, setStatus] = useState(initialStatus)
  const [foregroundUpload, setForegroundUpload] = useState(null)
  const [foregroundPolygon, setForegroundPolygon] = useState([])
  const [foregroundCutout, setForegroundCutout] = useState(null)
  const [backgroundAnalysis, setBackgroundAnalysis] = useState(null)
  const [selectedBackgroundObject, setSelectedBackgroundObject] = useState(null)
  const [placement, setPlacement] = useState({ x: 80, y: 80, scale: 1 })
  const [placementMode, setPlacementMode] = useState('front')
  const [result, setResult] = useState(null)
  const [foregroundExtractionMode, setForegroundExtractionMode] = useState('rembg')
  const [options, setOptions] = useState({
    harmonize: true,
    shadow: false,
    mode: 'draft',
    diffusionStrength: 0.35,
    depthBias: 0,
  })

  const canCompose = useMemo(
    () => foregroundCutout && backgroundAnalysis?.image_id && selectedBackgroundObject,
    [backgroundAnalysis?.image_id, foregroundCutout, selectedBackgroundObject],
  )

  async function handleForegroundUpload(event) {
    const file = event.target.files?.[0]
    if (!file) {
      return
    }

    try {
      setStatus('Uploading foreground image...')
      const uploaded = await uploadImage(file)
      setForegroundUpload(uploaded)
      setForegroundCutout(null)
      setResult(null)
      setStatus('Draw a polygon around the object you want to keep.')
    } catch (error) {
      setStatus(`Foreground upload failed: ${formatError(error, 'Unable to upload the foreground image.')}`)
    }
  }

  async function handleExtractObject() {
    if (!foregroundUpload || foregroundPolygon.length < 3) {
      setStatus('Add at least three polygon points before extracting the object.')
      return
    }

    try {
      setStatus(
        foregroundExtractionMode === 'rembg'
          ? 'Extracting selected foreground object with polygon + rembg...'
          : 'Extracting selected foreground object with polygon mask only...',
      )
      const cutout = await selectForeground({
        image_id: foregroundUpload.image_id,
        polygon: foregroundPolygon,
        extraction_mode: foregroundExtractionMode,
      })
      setForegroundCutout(cutout)
      setResult(null)
      setStatus(
        backgroundAnalysis
          ? 'Foreground object is ready. Select a background target on the original scene and choose behind, front, or inside.'
          : 'Foreground object is ready. Upload a background image next.',
      )
    } catch (error) {
      setStatus(`Foreground extraction failed: ${formatError(error, 'Unable to extract the selected object.')}`)
    }
  }

  async function handleBackgroundUpload(event) {
    const file = event.target.files?.[0]
    if (!file) {
      return
    }

    try {
      setStatus('Analyzing background with segmentation and depth estimation...')
      const analysis = await analyzeBackground(file)
      setBackgroundAnalysis(analysis)
      setSelectedBackgroundObject(null)
      setResult(null)
      setStatus('Background analysis completed. Select the target object directly on the background image.')
    } catch (error) {
      setStatus(`Background analysis failed: ${formatError(error, 'Unable to analyze the background image.')}`)
    }
  }

  function handleBackgroundObjectSelect(object) {
    setSelectedBackgroundObject(object)
    setResult(null)
    setStatus(`Target object selected. Choose whether the foreground should go ${placementMode} that object, then compose.`)
  }

  async function handleCompose() {
    if (!canCompose) {
      return
    }

    try {
      setStatus('Composing the final image...')
      const composed = await composeScene({
        foreground_image_id: foregroundCutout.image_id,
        background_image_id: backgroundAnalysis.image_id,
        segmentation_image_id: backgroundAnalysis.segmentation_image_id,
        depth_image_id: backgroundAnalysis.depth_image_id,
        placement: {
          foreground_image_id: foregroundCutout.image_id,
          background_image_id: backgroundAnalysis.image_id,
          x: placement.x,
          y: placement.y,
          scale: placement.scale,
          depth_bias: options.depthBias,
          occlusion_object_ids: [selectedBackgroundObject.id],
          placement_mode: placementMode,
          target_object_id: selectedBackgroundObject.id,
          target_object_bbox: selectedBackgroundObject.bbox,
          target_object_color: selectedBackgroundObject.color,
        },
        harmonize: options.harmonize,
        shadow: options.shadow,
        diffusion_strength: options.diffusionStrength,
        mode: options.mode,
      })
      setResult(composed)
      setStatus('Composition completed.')
    } catch (error) {
      setResult(null)
      setStatus(`Composition failed: ${formatError(error, 'Unable to generate the final composition image.')}`)
    }
  }

  return (
    <main className="app-shell">
      <section className="hero">
        <div>
          <p className="eyebrow">Foreground to background compositing</p>
          <h1>Depth-Aware Composition Studio</h1>
          <p className="hero-copy">
            Upload a foreground image, isolate one object, analyze the background with segmentation and depth,
            select a target background object, then choose whether the foreground should sit behind, in front of,
            or inside it.
          </p>
        </div>
        <div className="status-card">
          <span>Pipeline status</span>
          <strong>{status}</strong>
        </div>
      </section>

      <section className="panel-grid">
        <article className="panel">
          <h2>1. Foreground</h2>
          <label className="file-input">
            <span>Upload foreground image</span>
            <input type="file" accept="image/*" onChange={handleForegroundUpload} />
          </label>
          {foregroundUpload && (
            <>
              <div className="segmented-control" role="radiogroup" aria-label="Foreground extraction mode">
                <button
                  type="button"
                  className={foregroundExtractionMode === 'rembg' ? 'segment active' : 'segment'}
                  onClick={() => setForegroundExtractionMode('rembg')}
                >
                  Polygon + rembg
                </button>
                <button
                  type="button"
                  className={foregroundExtractionMode === 'polygon' ? 'segment active' : 'segment'}
                  onClick={() => setForegroundExtractionMode('polygon')}
                >
                  Polygon only
                </button>
              </div>
              <p className="helper-text">
                Use `Polygon + rembg` for stronger background cleanup, or `Polygon only` when you want the exact manual mask.
              </p>
              <ImagePolygonSelector src={imageUrl(foregroundUpload.url)} onChange={setForegroundPolygon} />
              <button className="primary" type="button" onClick={handleExtractObject}>
                Extract selected object
              </button>
            </>
          )}
          {foregroundCutout && (
            <div className="preview-card">
              <span>Extracted object</span>
              <img src={imageUrl(foregroundCutout.url)} alt="Extracted foreground object" />
            </div>
          )}
        </article>

        <article className="panel">
          <h2>2. Background Target</h2>
          <label className="file-input">
            <span>Upload background image</span>
            <input type="file" accept="image/*" onChange={handleBackgroundUpload} />
          </label>
          {backgroundAnalysis && (
            <div className="analysis-grid analysis-grid-stacked">
              <BackgroundObjectSelector
                backgroundSrc={imageUrl(`/api/images/${backgroundAnalysis.image_id}`)}
                objects={backgroundAnalysis.objects}
                selectedObjectId={selectedBackgroundObject?.id ?? null}
                onSelect={handleBackgroundObjectSelect}
              />
              <div className="preview-card">
                <span>Depth</span>
                <img src={imageUrl(backgroundAnalysis.depth_url)} alt="Background depth" />
              </div>
            </div>
          )}
        </article>
      </section>

      {canCompose && (
        <section className="panel compose-panel">
          <h2>3. Placement and composition</h2>
          <div className="compose-grid">
            <PlacementCanvas
              backgroundSrc={imageUrl(`/api/images/${backgroundAnalysis.image_id}`)}
              foregroundSrc={imageUrl(foregroundCutout.url)}
              depthSrc={imageUrl(backgroundAnalysis.depth_url)}
              targetObject={selectedBackgroundObject}
              placementMode={placementMode}
              onChange={setPlacement}
            />
            <div className="options-panel">
              <p className="helper-text">
                Target object: {selectedBackgroundObject.id} | bbox {selectedBackgroundObject.bbox.join(', ')}
              </p>
              <div className="mode-picker">
                <span className="helper-label">Placement mode</span>
                <div className="segmented-control segmented-control-wrap" role="radiogroup" aria-label="Placement mode">
                  {placementModes.map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      className={placementMode === mode ? 'segment active' : 'segment'}
                      onClick={() => setPlacementMode(mode)}
                    >
                      {mode}
                    </button>
                  ))}
                </div>
              </div>
              <label className="checkbox">
                <input
                  type="checkbox"
                  checked={options.harmonize}
                  onChange={(event) => setOptions((current) => ({ ...current, harmonize: event.target.checked }))}
                />
                Harmonize colors
              </label>
              <label className="checkbox">
                <input
                  type="checkbox"
                  checked={options.shadow}
                  onChange={(event) => setOptions((current) => ({ ...current, shadow: event.target.checked }))}
                />
                Add shadow
              </label>
              <label>
                Composition mode
                <select
                  value={options.mode}
                  onChange={(event) => setOptions((current) => ({ ...current, mode: event.target.value }))}
                >
                  <option value="draft">Draft</option>
                  <option value="refine">Refine</option>
                </select>
              </label>
              <label>
                Diffusion strength
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={options.diffusionStrength}
                  onChange={(event) =>
                    setOptions((current) => ({ ...current, diffusionStrength: Number(event.target.value) }))
                  }
                />
              </label>
              <label>
                Depth bias
                <input
                  type="range"
                  min="-80"
                  max="80"
                  step="1"
                  value={options.depthBias}
                  onChange={(event) => setOptions((current) => ({ ...current, depthBias: Number(event.target.value) }))}
                />
              </label>
              <button className="primary" type="button" onClick={handleCompose}>
                Run composition
              </button>
            </div>
          </div>
        </section>
      )}

      {result && (
        <section className="panel result-panel">
          <h2>4. Output</h2>
          <div className="preview-card final-preview">
            <img src={imageUrl(result.url)} alt="Final composited result" />
          </div>
        </section>
      )}
    </main>
  )
}
