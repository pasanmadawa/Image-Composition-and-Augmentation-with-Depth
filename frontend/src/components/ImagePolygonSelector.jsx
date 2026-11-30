import { useEffect, useRef, useState } from 'react'

function scalePoints(points, naturalSize, displaySize) {
  if (!naturalSize.width || !displaySize.width) {
    return points
  }
  const scaleX = naturalSize.width / displaySize.width
  const scaleY = naturalSize.height / displaySize.height
  return points.map((point) => ({
    x: point.x * scaleX,
    y: point.y * scaleY,
  }))
}

export default function ImagePolygonSelector({ src, onChange }) {
  const imageRef = useRef(null)
  const [points, setPoints] = useState([])
  const [dimensions, setDimensions] = useState({
    naturalWidth: 0,
    naturalHeight: 0,
    displayWidth: 0,
    displayHeight: 0,
  })

  useEffect(() => {
    onChange(scalePoints(points, {
      width: dimensions.naturalWidth,
      height: dimensions.naturalHeight,
    }, {
      width: dimensions.displayWidth,
      height: dimensions.displayHeight,
    }))
  }, [dimensions, onChange, points])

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

  function handleImageLoad() {
    setPoints([])
    updateSize()
  }

  function handleClick(event) {
    const rect = event.currentTarget.getBoundingClientRect()
    const nextPoint = {
      x: event.clientX - rect.left,
      y: event.clientY - rect.top,
    }
    setPoints((current) => [...current, nextPoint])
  }

  return (
    <div className="selector-shell">
      <div className="selector-header">
        <p>Click around the object to create a polygon mask.</p>
        <button type="button" onClick={() => setPoints([])}>Clear points</button>
      </div>
      <div className="selector-stage" onClick={handleClick}>
        <img ref={imageRef} src={src} alt="Foreground source" onLoad={handleImageLoad} />
        <svg className="selector-overlay" viewBox={`0 0 ${dimensions.displayWidth} ${dimensions.displayHeight}`}>
          {points.length > 1 && (
            <polyline
              fill="rgba(255, 113, 67, 0.2)"
              stroke="#ff7143"
              strokeWidth="2"
              points={points.map((point) => `${point.x},${point.y}`).join(' ')}
            />
          )}
          {points.map((point, index) => (
            <circle key={`${point.x}-${point.y}-${index}`} cx={point.x} cy={point.y} r="5" fill="#ffe27a" />
          ))}
        </svg>
      </div>
    </div>
  )
}
