import { useEffect, useRef, useState } from 'react'

function scaleBox(bbox, naturalSize, displaySize) {
  if (!naturalSize.width || !displaySize.width) {
    return null
  }

  const scaleX = displaySize.width / naturalSize.width
  const scaleY = displaySize.height / naturalSize.height
  const [x1, y1, x2, y2] = bbox

  return {
    left: x1 * scaleX,
    top: y1 * scaleY,
    width: Math.max(1, (x2 - x1 + 1) * scaleX),
    height: Math.max(1, (y2 - y1 + 1) * scaleY),
  }
}

function scalePoint(point, naturalSize, displaySize) {
  if (!point || !naturalSize.width || !displaySize.width) {
    return null
  }

  const scaleX = displaySize.width / naturalSize.width
  const scaleY = displaySize.height / naturalSize.height
  return {
    x: point[0] * scaleX,
    y: point[1] * scaleY,
  }
}

function scaleContour(contour, naturalSize, displaySize) {
  if (!Array.isArray(contour) || contour.length === 0 || !naturalSize.width || !displaySize.width) {
    return []
  }

  const scaleX = displaySize.width / naturalSize.width
  const scaleY = displaySize.height / naturalSize.height
  return contour.map(([x, y]) => ({ x: x * scaleX, y: y * scaleY }))
}

function labelWidth(objectId) {
  return Math.max(34, String(objectId).length * 9 + 20)
}

function formatLabel(labelName) {
  if (!labelName || String(labelName).startsWith('cluster-')) {
    return null
  }
  return String(labelName).replace(/[_-]+/g, ' ')
}

export default function BackgroundObjectSelector({ backgroundSrc, objects, selectedObjectId, onSelect }) {
  const imageRef = useRef(null)
  const [dimensions, setDimensions] = useState({
    naturalWidth: 0,
    naturalHeight: 0,
    displayWidth: 0,
    displayHeight: 0,
  })

  useEffect(() => {
    setDimensions({
      naturalWidth: 0,
      naturalHeight: 0,
      displayWidth: 0,
      displayHeight: 0,
    })
  }, [backgroundSrc])

  useEffect(() => {
    if (!imageRef.current || typeof ResizeObserver === 'undefined') {
      return undefined
    }

    const observer = new ResizeObserver(() => {
      updateSize()
    })
    observer.observe(imageRef.current)
    return () => observer.disconnect()
  }, [backgroundSrc])

  function updateSize() {
    if (!imageRef.current) {
      return
    }

    const rect = imageRef.current.getBoundingClientRect()
    setDimensions({
      naturalWidth: imageRef.current.naturalWidth,
      naturalHeight: imageRef.current.naturalHeight,
      displayWidth: rect.width,
      displayHeight: rect.height,
    })
  }

  function handleKeyDown(event, object) {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      onSelect(object)
    }
  }

  return (
    <div className="selector-shell background-selector-shell">
      <div className="selector-header selector-header-stack">
        <p>Click the real background object you want to use as the target. The highlighted outline comes from segmentation.</p>
      </div>
      <div className="selector-stage background-selector-stage">
        <img ref={imageRef} src={backgroundSrc} alt="Background scene" onLoad={updateSize} />
        <svg
          className="background-selector-overlay"
          viewBox={`0 0 ${dimensions.displayWidth || 1} ${dimensions.displayHeight || 1}`}
          aria-label="Background object selector"
        >
          {objects.map((object) => {
            const box = scaleBox(
              object.bbox,
              {
                width: dimensions.naturalWidth,
                height: dimensions.naturalHeight,
              },
              {
                width: dimensions.displayWidth,
                height: dimensions.displayHeight,
              },
            )
            if (!box) {
              return null
            }

            const contour = scaleContour(
              object.contour,
              {
                width: dimensions.naturalWidth,
                height: dimensions.naturalHeight,
              },
              {
                width: dimensions.displayWidth,
                height: dimensions.displayHeight,
              },
            )
            const labelPoint =
              scalePoint(
                object.center,
                {
                  width: dimensions.naturalWidth,
                  height: dimensions.naturalHeight,
                },
                {
                  width: dimensions.displayWidth,
                  height: dimensions.displayHeight,
                },
              ) ?? {
                x: box.left + box.width / 2,
                y: box.top + box.height / 2,
              }

            const isActive = object.id === selectedObjectId
            const labelBoxWidth = labelWidth(object.id)
            const labelX = Math.max(8, Math.min(dimensions.displayWidth - labelBoxWidth - 8, labelPoint.x - labelBoxWidth / 2))
            const labelY = Math.max(8, box.top + 8)

            return (
              <g
                key={object.id}
                className={isActive ? 'background-object-layer active' : 'background-object-layer'}
                role="button"
                tabIndex={0}
                onClick={() => onSelect(object)}
                onKeyDown={(event) => handleKeyDown(event, object)}
                aria-label={`Select object ${object.id}`}
              >
                {contour.length >= 3 ? (
                  <polygon className="background-object-shape" points={contour.map((point) => `${point.x},${point.y}`).join(' ')} />
                ) : (
                  <rect
                    className="background-object-shape"
                    x={box.left}
                    y={box.top}
                    width={box.width}
                    height={box.height}
                    rx="14"
                    ry="14"
                  />
                )}
                <rect className="background-object-label" x={labelX} y={labelY} width={labelBoxWidth} height="24" rx="12" ry="12" />
                <text className="background-object-label-text" x={labelX + labelBoxWidth / 2} y={labelY + 12}>
                  #{object.id}
                </text>
              </g>
            )
          })}
        </svg>
      </div>
      <div className="object-chip-row">
        {objects.map((object) => {
          const label = formatLabel(object.label_name)
          return (
            <button
              key={object.id}
              type="button"
              className={object.id === selectedObjectId ? 'object-chip active' : 'object-chip'}
              onClick={() => onSelect(object)}
            >
              {label ? `Object ${object.id} · ${label} · ${object.area}px` : `Object ${object.id} · ${object.area}px`}
            </button>
          )
        })}
      </div>
    </div>
  )
}
