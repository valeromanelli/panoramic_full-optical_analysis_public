"""Independent silhouette segmentation for registered, unflipped camera frames."""
import numpy as np
import cv2


def independent_heart_mask(frame):
    """Return uint8 0/255 silhouette in exactly the original pixel coordinates.

    This is an initial automatic segmentation; very noisy/low-contrast images
    should be visually reviewed. No hard-coded CAM flip, registration or warp.
    """
    frame=np.asarray(frame)
    if frame.ndim != 2:
        raise ValueError('Expected single grayscale fluorescence frame')
    im=frame.astype(np.float32)
    if not np.any(np.isfinite(im)):
        raise ValueError('Fluorescence frame has no finite data')
    low, high=np.nanpercentile(im,[2,99.5])
    if high <= low:
        raise ValueError('No contrast available to segment the heart')
    normalized=np.clip((im-low)/(high-low)*255,0,255).astype(np.uint8)
    normalized=cv2.GaussianBlur(normalized,(5,5),0)
    _, binary=cv2.threshold(normalized,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    k=max(3, (min(frame.shape)//48)|1)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,kernel)
    binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel)
    components,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not components:
        raise ValueError('No heart silhouette found')
    main=max(components,key=cv2.contourArea)
    mask=np.zeros_like(binary)
    cv2.drawContours(mask,[main],-1,255,thickness=cv2.FILLED)
    # Avoid generating false geometry from an implausible full-frame segmentation.
    area=np.count_nonzero(mask)
    if area < 0.002 * mask.size or area > 0.95*mask.size:
        raise ValueError('Implausible mask area; inspect TIFF contrast/threshold')
    return mask
