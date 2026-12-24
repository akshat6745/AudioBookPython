import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup, Tag, NavigableString, Comment
from bs4.element import CData, PreformattedString
from functools import lru_cache
import posixpath
import re
import os
from types import SimpleNamespace
from typing import List, Dict, Tuple, Optional
from urllib.parse import unquote
import threading
import uuid
from app.models.schemas import Chapter, Novel

def parse_epub_content(epub_content: bytes) -> Tuple[Novel, List[Dict], List[Dict], Optional[bytes]]:
    """
    Parse an EPUB file and extract its content using the table of contents.
    Returns (Novel, chapters, images_list, cover_image_bytes).
    """
    # Create an EPUB book object from the bytes
    temp_path = f"/tmp/{uuid.uuid4()}.epub"
    with open(temp_path, "wb") as f:
        f.write(epub_content)
    del epub_content  # can be 60 MB, on a server with little memory
    
    try:
        book = epub.read_epub(temp_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    
    # Extract metadata
    title = _metadata(book, 'title') or "Unknown Title"
    author = _metadata(book, 'creator') or "Unknown Author"
    
    # CSS classes that italicise text, for marking wholly italic paragraphs
    _STYLE.italic, _STYLE.normal = _font_style_classes(book)

    # Extract chapters using the table of contents
    firestore_chapters = extract_chapters_from_toc(book)
    firestore_chapters = _guard_coverage(book, firestore_chapters)
    
    chapters = [
        Chapter(number=c["chapterNumber"], title=c["chapterTitle"], content=c["content"])
        for c in firestore_chapters
    ]
    
    novel = Novel(
        title=title,
        author=author,
        chapters=chapters
    )
    
    # Extract cover image from EPUB
    cover_image = extract_cover_image(book)

    return novel, firestore_chapters, [], cover_image

def _metadata(book, name: str) -> Optional[str]:
    """The first one that isn't blank."""
    return next((value.strip() for value, *_ in book.get_metadata('DC', name) or []
                 if value and value.strip()), None)


def is_document(item) -> bool:
    """A page of text. ebooklib only knows them by the EPUB media type; older
    books say text/html."""
    return item.get_type() == ebooklib.ITEM_DOCUMENT or getattr(item, 'media_type', '') == 'text/html'


_NOT_TEXT = ['script', 'style', 'nav', 'header', 'footer']


def _page(item) -> BeautifulSoup:
    """A page without its page furniture. Ids in there stay as empty anchors,
    since a TOC may point at a heading inside <header>."""
    soup = BeautifulSoup(item.content, 'html.parser')
    for tag in soup(_NOT_TEXT):
        if tag.decomposed:
            continue
        for marked in [tag, *tag.find_all(id=True)]:
            if marked.get('id'):
                tag.insert_before(soup.new_tag('a', id=marked['id']))
        tag.decompose()
    return soup


def extract_chapters_from_toc(book) -> List[Dict]:
    """
    Extract chapters from the EPUB's table of contents.
    This flattens the nested TOC structure and extracts content for each entry.
    """
    toc = book.toc
    chapters = []
    chapter_number = 1
    
    # Flatten the TOC structure (ebooklib gives a single link for an empty one)
    documents = {it.file_name: it for it in book.get_items() if is_document(it)}
    toc_entries = _with_file_names(flatten_toc(toc) if isinstance(toc, (list, tuple)) else [], documents)

    @lru_cache(maxsize=4)   # entries often share a file; all pages at once is too much memory
    def page(file_name):
        return _page(documents[file_name])

    # A TOC entry often points at the first of several files (a novella split
    # into part0006..part0010). Each entry therefore also takes the following
    # spine files, up to the file where the next entry starts.
    spine_items = _spine_documents(book)
    spine_pos = {it.file_name: i for i, it in enumerate(spine_items)}
    toc_entries = _move_end_of_file_anchors(toc_entries, spine_items, spine_pos, page)
    toc_entries = _one_entry_per_place(toc_entries, page)
    starts = [_spine_index(spine_pos, getattr(e, 'href', None)) for e in toc_entries]
    
    # Process each TOC entry
    for entry_index, entry in enumerate(toc_entries):
        try:
            file_name, _, anchor = entry.href.partition('#')

            soup = page(file_name)
            title = (entry.title or '').strip() or extract_chapter_title(soup) or f"Chapter {chapter_number}"
            
            # Extract content, stopping where the next entry starts when it
            # is an anchor in this same file.
            stop_anchor = _next_anchor_in_file(toc_entries, entry_index, file_name)
            content = extract_content_from_soup(soup, anchor or None, stop_anchor)
            for extra in _continuation_items(spine_items, starts, entry_index):
                content.extend(extract_content_from_soup(page(extra.file_name)))
            content.extend(_lead_in_of_next_file(spine_items, starts, toc_entries, entry_index))
            
            if content and len(''.join(content).strip()) > 50:  # Only add if there's substantial content
                chapters.append({
                    "chapterNumber": chapter_number,
                    "chapterTitle": title,
                    "content": content,
                    "images": []  # Images support removed
                })
                chapter_number += 1
                
        except Exception as e:
            print(f"Error processing TOC entry: {e}")
            continue
    
    # If no chapters were extracted from TOC, fall back to file-based extraction
    if not chapters:
        chapters = fallback_file_based_extraction(book)
    
    return chapters

def _spine_documents(book) -> List:
    """Document items in reading (spine) order."""
    items = []
    for item_id, *_ in book.spine:
        item = book.get_item_with_id(item_id)
        if item is not None and is_document(item):
            items.append(item)
    return items


def _with_file_names(toc_entries: List, documents: Dict) -> List:
    """The entries with each href's file as the book names it: a TOC may write
    it %-encoded, or relative to its own folder. Entries whose file isn't in
    the book are left out."""
    out = []
    for e in toc_entries:
        name, _, anchor = (getattr(e, 'href', None) or '').partition('#')
        plain = re.sub(r'^(\.\./)+', '', posixpath.normpath(unquote(name))) if name else ''
        found = next((n for n in (name, plain) if n in documents), None)
        if found is None and plain:
            found = next((n for n in documents if n.endswith('/' + plain)), None)
        if found is None and plain:
            same_base = [n for n in documents if posixpath.basename(n) == posixpath.basename(plain)]
            found = same_base[0] if len(same_base) == 1 else None
        if found is not None:
            href = f"{found}#{unquote(anchor)}" if anchor else found
            out.append(SimpleNamespace(title=getattr(e, 'title', None), href=href))
    return out


def _one_entry_per_place(toc_entries: List, page) -> List:
    """No text twice. "Part One" and its "Chapter 1" often point at the same
    place: the last of such a run keeps it. An anchor the file doesn't have
    means the top of the file, unless an earlier entry is already in there."""
    out, places, files = [], [], set()
    for e in toc_entries:
        name, _, anchor = e.href.partition('#')
        href, place = e.href, (name, None)
        if anchor:
            soup = page(name)
            element = _find_anchor(soup, anchor)
            if element is None:
                if name in files:
                    continue
                href = name
            elif _within_body(element, soup.find('body') or soup) is not None:
                place = (name, anchor)
        entry = SimpleNamespace(title=e.title, href=href)
        if places and places[-1] == place:
            out[-1] = entry
        elif place not in places:
            out.append(entry)
            places.append(place)
            files.add(name)
    return out


def _spine_index(spine_pos: Dict[str, int], href: Optional[str]) -> Optional[int]:
    if not href:
        return None
    file_name = href.split('#')[0]
    if file_name in spine_pos:
        return spine_pos[file_name]
    for name, i in spine_pos.items():
        if name.endswith(file_name):
            return i
    return None


def _words(chapters: List[Dict]) -> int:
    return sum(len(p.split()) for c in chapters for p in c["content"])


def _guard_coverage(book, chapters: List[Dict]) -> List[Dict]:
    """If the TOC-based chapters hold well under the book's text (a TOC this
    parser misreads), use reading-order (spine) extraction instead, so a book
    is never silently cut short."""
    total = 0
    for item in _spine_documents(book):
        soup = _page(item)
        total += len((soup.find('body') or soup).get_text(" ").split())
    if total < 2000 or _words(chapters) >= 0.8 * total:
        return chapters
    from app.services.epub_parser_spine import extract_chapters_from_spine
    spine_chapters = extract_chapters_from_spine(book)
    if _words(spine_chapters) > _words(chapters):
        for c in spine_chapters:
            c.pop("sourceFile", None)
        return spine_chapters
    return chapters


def _move_end_of_file_anchors(toc_entries: List, spine_items: List, spine_pos: Dict[str, int], page) -> List:
    """Calibre splits sometimes leave a chapter's anchor on an empty marker at
    the END of the previous file. Such an entry really starts at the next spine
    file; return entries with that href corrected (others unchanged)."""
    out = []
    for e in toc_entries:
        href = getattr(e, 'href', None)
        new_href = href
        if href and '#' in href:
            name, _, anchor = href.partition('#')
            i = _spine_index(spine_pos, href)
            if i is not None and i + 1 < len(spine_items):
                soup = page(spine_items[i].file_name)
                body = soup.find('body') or soup
                start = _within_body(_find_anchor(soup, anchor), body)
                if start is not None:
                    after = ''.join(extract_content_from_elements(_between(body, _block_of(start, body))))
                    whole = ''.join(extract_content_from_soup(soup))
                    # A trailing marker: the file's text is before it, none
                    # after. (A short title page has little text either side.)
                    if len(after.strip()) < 50 and len(whole) - len(after) >= 500:
                        new_href = spine_items[i + 1].file_name
        out.append(SimpleNamespace(title=getattr(e, 'title', None), href=new_href))
    return out


def _next_anchor_in_file(toc_entries: List, k: int, file_name: str) -> Optional[str]:
    """The anchor of the next TOC entry when it points into the same file."""
    for nxt in toc_entries[k + 1:]:
        href = getattr(nxt, 'href', None)
        if not href:
            continue
        name, _, anchor = href.partition('#')
        if name == file_name or name.endswith(file_name) or file_name.endswith(name):
            return anchor or None
        return None
    return None


def _find_anchor(soup: BeautifulSoup, anchor: Optional[str]):
    if not anchor:
        return None
    return soup.find(id=anchor) or soup.find('a', {'name': anchor})


def _within_body(element, body):
    """The anchor element if it lies inside <body>; None when it is <body>
    itself or outside it (Calibre puts the chapter id on <body>), which means
    "the whole file"."""
    if element is None or element is body:
        return None
    return element if body in element.parents else None


_BLOCK_NAMES = {'p', 'div', 'section', 'article', 'aside', 'blockquote', 'main', 'center', 'address',
                'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'hgroup', 'li', 'ul', 'ol', 'dl', 'dt', 'dd',
                'table', 'caption', 'thead', 'tbody', 'tfoot', 'tr', 'pre', 'figure', 'figcaption',
                'details', 'summary', 'form', 'fieldset'}


def _block_of(element, body):
    """The block an anchor marks: the paragraph or heading around it, or the
    anchor itself when it stands between blocks."""
    node = element
    while (node.parent is not body and node.name not in _BLOCK_NAMES
           and node.parent.find(list(_BLOCK_NAMES), recursive=False) is None):
        node = node.parent
    return node


def _between(body, start=None, stop=None) -> List:
    """The nodes from `start` (None: the top) up to `stop` (None, or a place
    before `start`: the end), in reading order, whatever they are nested in.
    A None in the list is the edge of a block that is only partly taken."""
    if start is not None and start is stop:
        return []
    out = []
    started = start is None
    around_start = {id(p) for p in start.parents} if start is not None else set()
    around_stop = {id(p) for p in stop.parents} if stop is not None else set()

    def visit(container) -> bool:
        nonlocal started
        for child in container.children:
            if started and child is stop:
                return True
            started = started or child is start
            if started and id(child) not in around_stop:
                out.append(child)
            elif id(child) in around_stop or id(child) in around_start:
                out.append(None)
                if visit(child):
                    return True
                out.append(None)
        return False

    visit(body)
    return out


def _continuation_items(spine_items: List, starts: List[Optional[int]], k: int) -> List:
    """Spine files after entry k's own file, up to the next file any entry starts in.

    Nothing when entry k isn't in the spine, or when a later entry starts in
    the same file (anchors within one file: the last of them continues). The
    entry that starts last runs to the end of the spine.
    """
    start = starts[k]
    if start is None or start in starts[k + 1:]:
        return []
    end = min((s for s in starts if s is not None and s > start), default=len(spine_items))
    return spine_items[start + 1:end]


def _lead_in_of_next_file(spine_items: List, starts: List[Optional[int]],
                          toc_entries: List, k: int) -> List[str]:
    """The end of entry k when the file split falls mid-chapter: the text at
    the top of the file where the next entry starts, before that entry's
    anchor (Moby-Dick: a file opens with the end of chapter 16, then the
    anchor of chapter 17). Nothing when entry k is followed by another entry
    in its own file, or the next entry starts at the top of its file."""
    start = starts[k]
    if start is None or start in starts[k + 1:]:
        return []
    end = min((s for s in starts if s is not None and s > start), default=None)
    if end is None:
        return []
    nxt = next(e for e, s in zip(toc_entries, starts) if s == end)
    anchor = (getattr(nxt, 'href', None) or '').partition('#')[2]
    if not anchor:
        return []
    return extract_content_before(_page(spine_items[end]), anchor)


def extract_content_before(soup: BeautifulSoup, stop_anchor: str) -> List[str]:
    """The text of a file before the block holding `stop_anchor`."""
    body = soup.find('body') or soup
    stop = _within_body(_find_anchor(soup, stop_anchor), body)
    if stop is None:
        return []
    return extract_content_from_elements(_between(body, None, _block_of(stop, body)))


def flatten_toc(toc, result=None) -> List:
    """
    Recursively flatten the nested TOC structure.
    TOC can be a list of Links or tuples of (Link, [children]).
    """
    if result is None:
        result = []
    
    for item in toc:
        if isinstance(item, tuple):
            # This is a section with children: (section_link, [children])
            section, children = item
            if hasattr(section, 'href'):
                result.append(section)
            # Recursively process children
            if children:
                flatten_toc(children, result)
        elif hasattr(item, 'href'):
            # This is a direct link
            result.append(item)
    
    return result

# "cover.xhtml" and "title-page.xhtml", not "discovery.xhtml".
_NOT_A_CHAPTER = re.compile(r'(?<![a-z])(cover|toc|nav|copyright|title|title_?page)(?![a-z])[^/]*$')


def fallback_file_based_extraction(book) -> List[Dict]:
    """
    Fallback method to extract chapters when TOC is not available or empty.
    This uses the original file-based approach with improved title extraction.
    """
    chapters = []
    chapter_number = 1
    items = _spine_documents(book) or sorted(filter(is_document, book.get_items()), key=lambda x: x.file_name)
    
    for item in items:
        # Skip obvious non-chapter files
        if _NOT_A_CHAPTER.search(item.file_name.lower()):
            continue
        
        soup = _page(item)
        
        # Extract title
        title = extract_chapter_title(soup) or f"Chapter {chapter_number}"
        
        # Extract content
        content = extract_content_from_soup(soup)
        
        if content and len(''.join(content).strip()) > 100:
            chapters.append({
                "chapterNumber": chapter_number,
                "chapterTitle": title,
                "content": content,
                "images": []  # Images support removed
            })
            chapter_number += 1
    
    return chapters

def extract_chapter_title(soup: BeautifulSoup) -> str:
    """Extract chapter title from soup."""
    # Try to find a heading tag
    for tag in ['h1', 'h2', 'h3', 'h4']:
        found = soup.find(tag)
        if found:
            title = found.get_text().strip()
            if title:
                return title[:200]
    
    # Fallback to paragraph-based title detection
    for p in soup.find_all('p')[:5]:
        text = p.get_text().strip()
        # Short, and not "Part of him knew ...": those are sentences.
        if len(text) <= 100 and re.match(
            r'^(chapter|prologue|epilogue|part|interlude|section)(?!\s+of\b)(\s+|$)', text, re.IGNORECASE
        ):
            return text
    
    return ""

def extract_content_from_soup(soup: BeautifulSoup, anchor: Optional[str] = None,
                              stop_anchor: Optional[str] = None) -> List[str]:
    """
    Extract content from the soup.
    With `anchor`, start at the block holding that element; with
    `stop_anchor`, stop before the block holding that one (the next chapter
    in the same file). Without anchors, take the whole body.
    """
    body = soup.find('body') or soup
    start = _within_body(_find_anchor(soup, anchor), body)
    stop = _within_body(_find_anchor(soup, stop_anchor), body)
    return extract_content_from_elements(_between(
        body, start and _block_of(start, body), stop and _block_of(stop, body)))

class Para(str):
    """A paragraph's text, plus whether all of its letters are italic in the
    book (epigraphs, letters, journal excerpts, long thoughts). Behaves as a
    plain str everywhere else."""
    italic = False


def _para(text: str, italic: bool) -> "Para":
    p = Para(text)
    p.italic = italic
    return p


_ITALIC_TAGS = {'em', 'i', 'cite', 'dfn', 'var'}
_STYLE = threading.local()   # italic/normal CSS classes of the book being parsed


def _font_style_classes(book) -> Tuple[set, set]:
    """CSS classes whose rules set font-style italic (or back to normal)."""
    italic, normal = set(), set()
    for item in book.get_items_of_type(ebooklib.ITEM_STYLE):
        try:
            css = item.get_content().decode('utf-8', 'ignore')
        except Exception:
            continue
        css = re.sub(r'/\*.*?\*/', '', css, flags=re.S)
        for selectors, body in re.findall(r'([^{}]+)\{([^{}]*)\}', css):
            m = re.search(r'font-style\s*:\s*(\w+)', body)
            if not m:
                continue
            target = italic if m.group(1).lower() in ('italic', 'oblique') else normal
            for sel in selectors.split(','):
                last = sel.strip().split()[-1] if sel.strip() else ''
                cm = re.fullmatch(r'[a-zA-Z0-9]*\.([\w-]+)', last)
                if cm:
                    target.add(cm.group(1))
    return italic - normal, normal


def _declared_style(tag) -> Optional[bool]:
    """True/False when this tag itself makes its text italic/upright."""
    style = (tag.get('style') or '') if hasattr(tag, 'get') else ''
    m = re.search(r'font-style\s*:\s*(\w+)', style)
    if m:
        return m.group(1).lower() in ('italic', 'oblique')
    classes = set(tag.get('class') or []) if hasattr(tag, 'get') else set()
    if classes & getattr(_STYLE, 'normal', set()):
        return False
    if tag.name in _ITALIC_TAGS or classes & getattr(_STYLE, 'italic', set()):
        return True
    return None


def _is_italic(node) -> bool:
    for parent in node.parents:
        if parent.name in ('body', '[document]'):
            break
        declared = _declared_style(parent)
        if declared is not None:
            return declared
    return False


def _letters(node) -> Tuple[int, int]:
    """(letters, italic letters) under a text node or tag."""
    strings = [node] if isinstance(node, NavigableString) else [
        s for s in node.descendants
        if isinstance(s, NavigableString) and not isinstance(s, Comment)]
    total = ital = 0
    for s in strings:
        n = sum(ch.isalnum() for ch in s)
        if n:
            total += n
            ital += n if _is_italic(s) else 0
    return total, ital


# What ends a paragraph, or a word, when found inside an inline element.
_SPLITTING = list(_BLOCK_NAMES | {'br', 'hr', 'td', 'th'})


def extract_content_from_elements(elements) -> List[str]:
    """Extract formatted content from a list of elements/tags. Paragraphs are
    `Para` strings that record whether they are wholly italic."""
    content = []
    current_buffer = []
    counts = [0, 0]   # letters, italic letters in the buffer

    def flush_buffer():
        text = re.sub(r'\s+', ' ', "".join(current_buffer)).strip()
        if text:
            content.append(_para(text, counts[0] > 0 and counts[1] == counts[0]))
        current_buffer.clear()
        counts[0] = counts[1] = 0

    def add(node, text):
        current_buffer.append(text)
        total, ital = _letters(node)
        counts[0] += total
        counts[1] += ital

    def process(nodes):
        for node in nodes:
            if node is None:   # the edge of a block, see _between
                flush_buffer()
            elif isinstance(node, NavigableString):
                # Not comments and the like. A line break in the file is a space.
                if isinstance(node, CData) or not isinstance(node, PreformattedString):
                    add(node, str(node))
            elif node.name in ('br', 'hr'):
                flush_buffer()
            elif node.name in _BLOCK_NAMES:
                flush_buffer()
                process(node.children)
                flush_buffer()
            elif node.name in ('td', 'th'):   # a table row is one paragraph
                current_buffer.append(' ')
                process(node.children)
                current_buffer.append(' ')
            elif node.find(_SPLITTING) is not None:
                process(node.children)
            else:
                # Inline element (em, strong, span, etc.)
                add(node, node.get_text())

    process(elements)
    flush_buffer()
    return content

def extract_cover_image(book) -> Optional[bytes]:
    """
    Extract the cover image from an EPUB book.
    Tries multiple strategies: metadata, item properties, filename heuristics.
    Returns raw image bytes or None.
    """
    # Strategy 1: Check metadata for cover reference
    cover_id = None
    for meta in book.get_metadata('OPF', 'meta') or []:
        attrs = meta[1] if len(meta) > 1 else {}
        if attrs.get('name') == 'cover':
            cover_id = attrs.get('content')
            break

    if cover_id:
        for item in book.get_items():
            if item.get_id() == cover_id:
                return item.get_content()

    # Strategy 2: Look for items with 'cover-image' property
    for item in book.get_items():
        props = getattr(item, 'properties', []) or []
        if 'cover-image' in props:
            return item.get_content()

    # Strategy 3: Filename heuristics for image items
    for item in book.get_items_of_type(ebooklib.ITEM_IMAGE):
        name = (item.file_name or '').lower()
        if 'cover' in name:
            return item.get_content()

    # Strategy 4: First image item as fallback
    images = list(book.get_items_of_type(ebooklib.ITEM_IMAGE))
    if images:
        # Pick the largest image (likely the cover)
        largest = max(images, key=lambda i: len(i.get_content()))
        if len(largest.get_content()) > 5000:  # Skip tiny icons
            return largest.get_content()

    return None
