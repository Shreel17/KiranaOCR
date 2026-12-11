import { useEffect, useRef, useState } from 'react'
import './App.css'

const MAX_FILE_SIZE = 10 * 1024 * 1024
const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp']

function formatMoney(value, currency = 'INR') {
  const amount = Number(value ?? 0)
  return new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency,
    maximumFractionDigits: 2,
  }).format(Number.isFinite(amount) ? amount : 0)
}

function App() {
  const fileInput = useRef(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [dragging, setDragging] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [showText, setShowText] = useState(false)

  const bill = result?.bill
  const validation = result?.validation

  useEffect(() => {
    if (!file) {
      setPreview('')
      return
    }

    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function selectFile(selected) {
    setError('')
    setResult(null)

    if (!selected) return

    if (!ACCEPTED_TYPES.includes(selected.type)) {
      setFile(null)
      setError('Please select a JPEG, PNG, or WEBP image.')
      return
    }

    if (selected.size > MAX_FILE_SIZE) {
      setFile(null)
      setError('Image must be 10 MB or smaller.')
      return
    }

    setFile(selected)
  }

  async function processBill() {
    if (!file) {
      setError('Choose a bill image before processing.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await fetch('/api/v1/bills/process', {
        method: 'POST',
        body: formData,
      })

      const data = await response.json().catch(() => ({}))

      if (!response.ok) {
        const detail = data.detail
        throw new Error(
          typeof detail === 'string'
            ? detail
            : Array.isArray(detail)
              ? detail.map((item) => item.msg).join(', ')
              : `Bill processing failed (${response.status}).`,
        )
      }

      if (!data.bill) {
        throw new Error('The server response did not contain bill data.')
      }

      setResult(data)
    } catch (err) {
      setError(
        err.message || 'Unable to connect to the OCR service. Check that the backend is running.',
      )
    } finally {
      setLoading(false)
    }
  }

  function updateBill(field, value) {
    setResult((current) => ({
      ...current,
      bill: { ...current.bill, [field]: value },
    }))
  }

  function updateItem(index, field, value) {
    setResult((current) => {
      const items = [...current.bill.items]
      items[index] = { ...items[index], [field]: value }

      if (field === 'amount') items[index].price = value
      if (field === 'price') items[index].amount = value

      return {
        ...current,
        bill: { ...current.bill, items },
      }
    })
  }

  function addItem() {
    setResult((current) => ({
      ...current,
      bill: {
        ...current.bill,
        items: [
          ...current.bill.items,
          { name: '', quantity: 1, unit: 'pcs', rate: 0, amount: 0, price: 0 },
        ],
      },
    }))
  }

  function removeItem(index) {
    setResult((current) => ({
      ...current,
      bill: {
        ...current.bill,
        items: current.bill.items.filter((_, itemIndex) => itemIndex !== index),
      },
    }))
  }

  function exportBill() {
    if (!bill) return

    const output = {
      ...bill,
      items: bill.items,
      validation,
      recognized_text: result.recognized_text,
    }

    const blob = new Blob([JSON.stringify(output, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = 'kirana-bill.json'
    anchor.click()
    URL.revokeObjectURL(url)
  }

  function reset() {
    setFile(null)
    setResult(null)
    setError('')
    setShowText(false)
    if (fileInput.current) fileInput.current.value = ''
  }

  const candidates = bill?.numeric_ocr_candidates ?? []
  const issues = validation?.issues ?? []
  const status = validation?.review_status ?? 'unknown'

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#">
          <span className="brand-icon">K</span>
          <span>Kirana<span className="brand-light">OCR</span></span>
        </a>

        <div className="side-label">WORKSPACE</div>
        <div className="nav-item active">
          <span aria-hidden="true">&#9635;</span> Bill extraction
        </div>
        <div className="nav-item muted">
          <span aria-hidden="true">&#128196;</span> Recent activity
          <span className="coming">Soon</span>
        </div>

        <div className="sidebar-bottom">
          <div className="status-dot" />
          <div>
            <strong>Local workspace</strong>
            <small>OCR processing system</small>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> Bill extraction</div>
          <div className="topbar-right">
            <span className="connection"><i /> API workspace</span>
            <div className="avatar">K</div>
          </div>
        </header>

        <div className="page-content">
          <section className="page-heading">
            <div>
              <div className="eyebrow">SMART BILL RECOGNITION</div>
              <h1>Bill extraction</h1>
              <p>Turn handwritten kirana bills into structured, editable data.</p>
            </div>
            {result && (
              <button className="button button-secondary" onClick={reset}>
                + New bill
              </button>
            )}
          </section>

          <section className="workflow-strip">
            <div className="workflow-step current">
              <span>01</span><div><strong>Upload</strong><small>Choose an image</small></div>
            </div>
            <div className="workflow-line" />
            <div className={`workflow-step ${result ? 'complete' : ''}`}>
              <span>02</span><div><strong>Extract</strong><small>Recognize bill data</small></div>
            </div>
            <div className="workflow-line" />
            <div className={`workflow-step ${result ? 'complete' : ''}`}>
              <span>03</span><div><strong>Review</strong><small>Verify the result</small></div>
            </div>
          </section>

          <div className="workspace-grid">
            <section className="panel upload-panel">
              <div className="panel-heading">
                <div>
                  <h2>Upload bill image</h2>
                  <p>Upload a clear photo or scan of your bill.</p>
                </div>
                <span className="step-tag">STEP 01</span>
              </div>

              <input
                ref={fileInput}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                hidden
                onChange={(event) => selectFile(event.target.files?.[0])}
              />

              <div
                className={`dropzone ${dragging ? 'dragging' : ''} ${preview ? 'has-preview' : ''}`}
                onDragOver={(event) => {
                  event.preventDefault()
                  setDragging(true)
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(event) => {
                  event.preventDefault()
                  setDragging(false)
                  selectFile(event.dataTransfer.files?.[0])
                }}
                onClick={() => fileInput.current?.click()}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault()
                    fileInput.current?.click()
                  }
                }}
                role="button"
                tabIndex={0}
                aria-label="Choose or drop a bill image"
              >
                {preview ? (
                  <div className="preview-wrap">
                    <img src={preview} alt="Selected bill preview" />
                    <span className="preview-label">Selected image</span>
                  </div>
                ) : (
                  <div className="drop-content">
                    <div className="upload-icon">&#8682;</div>
                    <strong>Drop your bill image here</strong>
                    <span>or <b>browse files</b> from your device</span>
                    <small>JPEG, PNG or WEBP · Maximum 10 MB</small>
                  </div>
                )}
              </div>

              {file && (
                <div className="file-info">
                  <div className="file-symbol">IMG</div>
                  <div className="file-details">
                    <strong>{file.name}</strong>
                    <small>{(file.size / 1024 / 1024).toFixed(2)} MB</small>
                  </div>
                  <button className="remove-file" onClick={(event) => {
                    event.stopPropagation()
                    reset()
                  }} aria-label="Remove image">×</button>
                </div>
              )}

              {error && <div className="error-message">&#9888; {error}</div>}

              <button
                className="button button-primary process-button"
                disabled={!file || loading}
                onClick={processBill}
              >
                {loading ? <><span className="spinner" /> Processing bill...</> : <>? Process bill <span>?</span></>}
              </button>

              <div className="privacy-note">
                <span>&#128274;</span> Images are processed by your configured local OCR service.
              </div>
            </section>

            <section className="panel result-panel">
              <div className="panel-heading">
                <div>
                  <h2>Extracted information</h2>
                  <p>Review and correct recognized bill details.</p>
                </div>
                <span className="step-tag">STEP 02–03</span>
              </div>

              {!result ? (
                <div className="empty-state">
                  <div className="empty-illustration">
                    <div className="paper-icon"><span /><span /><span /><b /></div>
                    <div className="sparkle sparkle-one">&#10022;</div>
                    <div className="sparkle sparkle-two">&#10023;</div>
                  </div>
                  <h3>Your bill data will appear here</h3>
                  <p>Upload an image and select <strong>Process bill</strong> to extract its details.</p>
                  <div className="empty-features">
                    <span>&#10003; Item recognition</span>
                    <span>&#10003; Amount validation</span>
                    <span>&#10003; Editable results</span>
                  </div>
                </div>
              ) : (
                <div className="result-content">
                  <div className={`review-banner ${status}`}>
                    <span>{status === 'valid' ? '\u2713' : '!'}</span>
                    <div>
                      <strong>
                        {status === 'valid' ? 'Validation passed' :
                          status === 'review_required' ? 'Review recommended' :
                            status === 'invalid' ? 'Validation issues found' : 'Processing complete'}
                      </strong>
                      <small>
                        {issues.length
                          ? `${issues.length} validation issue(s) reported. Please review below.`
                          : 'Check the extracted details before using this bill.'}
                      </small>
                    </div>
                  </div>

                  <div className="field-grid">
                    <label className="field">
                      <span>Shop name</span>
                      <input value={bill.shop_name ?? ''} onChange={(e) => updateBill('shop_name', e.target.value)} placeholder="Shop name" />
                    </label>
                    <label className="field">
                      <span>Customer name</span>
                      <input value={bill.customer_name ?? ''} onChange={(e) => updateBill('customer_name', e.target.value)} placeholder="Customer name" />
                    </label>
                    <label className="field">
                      <span>Bill date</span>
                      <input type="date" value={bill.bill_date ?? ''} onChange={(e) => updateBill('bill_date', e.target.value)} />
                    </label>
                    <label className="field">
                      <span>Currency</span>
                      <select value={bill.currency ?? 'INR'} onChange={(e) => updateBill('currency', e.target.value)}>
                        <option value="INR">INR – Indian Rupee</option>
                        <option value="USD">USD – US Dollar</option>
                      </select>
                    </label>
                  </div>

                  <div className="items-heading">
                    <div><h3>Bill items</h3><span>{bill.items?.length ?? 0} line items</span></div>
                    <button className="text-button" onClick={addItem}>+ Add item</button>
                  </div>

                  <div className="table-scroll">
                    <table className="items-table">
                      <thead>
                        <tr>
                          <th>ITEM</th><th>QTY</th><th>UNIT</th><th>RATE</th><th>AMOUNT</th><th></th>
                        </tr>
                      </thead>
                      <tbody>
                        {(bill.items ?? []).map((item, index) => (
                          <tr key={index}>
                            <td><input aria-label={`Item ${index + 1} name`} value={item.name ?? ''} onChange={(e) => updateItem(index, 'name', e.target.value)} /></td>
                            <td><input aria-label={`Item ${index + 1} quantity`} type="number" min="0" step="any" value={item.quantity ?? ''} onChange={(e) => updateItem(index, 'quantity', e.target.value)} /></td>
                            <td><input aria-label={`Item ${index + 1} unit`} value={item.unit ?? ''} onChange={(e) => updateItem(index, 'unit', e.target.value)} /></td>
                            <td><input aria-label={`Item ${index + 1} rate`} type="number" min="0" step="any" value={item.rate ?? ''} onChange={(e) => updateItem(index, 'rate', e.target.value)} /></td>
                            <td><input aria-label={`Item ${index + 1} amount`} type="number" min="0" step="any" value={item.amount ?? item.price ?? ''} onChange={(e) => updateItem(index, 'amount', e.target.value)} /></td>
                            <td><button className="delete-row" onClick={() => removeItem(index)} aria-label={`Remove item ${index + 1}`}>×</button></td>
                          </tr>
                        ))}
                        {bill.items?.length === 0 && (
                          <tr><td colSpan="6" className="no-items">No line items recognized. Add one manually.</td></tr>
                        )}
                      </tbody>
                    </table>
                  </div>

                  <div className="totals-grid">
                    <label className="field">
                      <span>Subtotal</span>
                      <input type="number" min="0" step="any" value={bill.subtotal ?? ''} onChange={(e) => updateBill('subtotal', e.target.value)} />
                    </label>
                    <label className="field">
                      <span>Tax</span>
                      <input type="number" min="0" step="any" value={bill.tax ?? ''} onChange={(e) => updateBill('tax', e.target.value)} />
                    </label>
                    <label className="field total-field">
                      <span>Grand total</span>
                      <input type="number" min="0" step="any" value={bill.total ?? ''} onChange={(e) => updateBill('total', e.target.value)} />
                    </label>
                  </div>

                  <div className="total-preview">
                    <span>Bill total</span>
                    <strong>{formatMoney(bill.total, bill.currency)}</strong>
                  </div>

                  {(issues.length > 0 || candidates.length > 0) && (
                    <div className="warnings-section">
                      <h3>Items requiring attention</h3>
                      {issues.map((issue, index) => (
                        <div className={`issue-row ${issue.severity}`} key={`issue-${index}`}>
                          <span>!</span><div><strong>{issue.code?.replaceAll('_', ' ') ?? 'Validation issue'}</strong><p>{issue.message}</p></div>
                        </div>
                      ))}
                      {candidates.filter((candidate) => candidate.conflict).map((candidate, index) => (
                        <div className="issue-row warning" key={`candidate-${index}`}>
                          <span>!</span><div>
                            <strong>Numeric OCR conflict{candidate.item_name ? ` · ${candidate.item_name}` : ''}</strong>
                            <p>{candidate.field}: OCR read “{candidate.original_text}”; focused read “{candidate.focused_text}”. Verify this value manually.</p>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="result-actions">
                    <button className="button button-secondary" onClick={() => setShowText((value) => !value)}>
                      {showText ? 'Hide' : 'View'} recognized text
                    </button>
                    <button className="button button-primary" onClick={exportBill}>Export JSON &#8599;</button>
                  </div>

                  {showText && (
                    <div className="recognized-text">
                      <strong>Raw OCR text</strong>
                      <pre>{result.recognized_text || 'No recognized text returned.'}</pre>
                    </div>
                  )}
                  <p className="local-edit-note">Edits are currently local to this session. Export the JSON to keep your reviewed bill.</p>
                </div>
              )}
            </section>
          </div>

          <footer className="page-footer">
            <span>KiranaOCR <b>·</b> Bill intelligence workspace</span>
            <span>Built for structured bill extraction</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
