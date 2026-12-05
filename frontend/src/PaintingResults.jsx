import React, { useRef, useState } from "react"

//This file defines the format of the paintings that the search returns
//It also allows you to click on the images to view them at a higher resolution

export default function PaintingResults({ paintings }) {
    const [selectedPainting, setSelectedPainting] = useState(null)
    const [visible, setVisible] = useState(24)
    const popup = useRef(null)

    function openPainting(painting) {
        setSelectedPainting(painting)
        popup.current.showModal()
    }
    return (
        <>
            <div className="paintings">
                {paintings.slice(0, visible).map((painting) => (
                    <button key={painting.id} type="button" onClick={() => openPainting(painting)}>
                        <img src={painting.imageUrl.replace(/^\/images\//, "/api/thumbnails/")}
                            alt={painting.title} loading="lazy" decoding="async" fetchPriority="low" />
                    </button>
                ))}
            </div>
            {visible < paintings.length && (
                <button className="showMore" onClick={() => setVisible(visible + 24)}>Show more</button>
            )}
            <dialog ref={popup} className="imagePopup" aria-label={selectedPainting?.title || "Painting"}
                onClose={() => setSelectedPainting(null)}
                onClick={(event) => {
                    if (event.target === event.currentTarget) popup.current.close()
                }}>
                <button type="button" onClick={() => popup.current.close()} autoFocus>Close</button>
                {selectedPainting && (
                    <img src={selectedPainting.imageUrl} alt={selectedPainting.title} />
                )}
            </dialog>
        </>
    )
}
