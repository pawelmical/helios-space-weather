export const $ = <E extends Element = HTMLElement>(selector: string) => {
  const found = document.querySelector<E>(selector)
  if (!found) throw new Error(`Missing element ${selector}`)
  return found
}

type Child = Node | string
export function el<K extends keyof HTMLElementTagNameMap>(tag: K, attributes: Record<string, string> = {}, ...children: Child[]) {
  const node = document.createElement(tag)
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value)
  node.append(...children)
  return node
}

// Write only what changed: these run on every frame.
export function say(node: Element, text: string) {
  if (node.textContent !== text) node.textContent = text
}

// A row of buttons of which one is pressed.
export function choice<T extends string | number>(host: HTMLElement, label: string, options: { value: T, name: string }[], pick: (value: T) => void) {
  const buttons = options.map(({ value, name }) => {
    const button = el('button', { type: 'button', 'data-value': String(value) }, name)
    button.addEventListener('click', () => pick(value))
    return button
  })
  host.className += ' choice'
  host.replaceChildren(el('div', { role: 'group', 'aria-label': label }, ...buttons))
  return (value: T) => {
    for (const button of buttons) {
      const pressed = button.dataset.value === String(value)
      if (button.getAttribute('aria-pressed') === String(pressed)) continue
      button.setAttribute('aria-pressed', String(pressed))
      if (pressed) host.scrollTo({ left: button.offsetLeft - (host.clientWidth - button.offsetWidth) / 2 })
    }
  }
}
