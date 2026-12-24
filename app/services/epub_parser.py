import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup, Tag, NavigableString, Comment
import re
import os
from typing import List, Dict, Tuple, Optional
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
    title = book.get_metadata('DC', 'title')[0][0] if book.get_metadata('DC', 'title') else "Unknown Title"
    author = book.get_metadata('DC', 'creator')[0][0] if book.get_metadata('DC', 'creator') else "Unknown Author"
    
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

def extract_chapters_from_toc(book) -> List[Dict]:
    """
    Extract chapters from the EPUB's table of contents.
    This flattens the nested TOC structure and extracts content for each entry.
    """
    toc = book.toc
    chapters = []
    chapter_number = 1
    
    # Flatten the TOC structure
    toc_entries = flatten_toc(toc)

    # A TOC entry often points at the first of several files (a novella split
    # into part0006..part0010). Each entry therefore also takes the following
    # spine files, up to the file where the next entry starts.
    spine_items = _spine_documents(book)
    spine_pos = {it.file_name: i for i, it in enumerate(spine_items)}
    toc_entries = _move_end_of_file_anchors(toc_entries, spine_items, spine_pos)
    starts = [_spine_index(spine_pos, getattr(e, 'href', None)) for e in toc_entries]
    
    # Process each TOC entry
    for entry_index, entry in enumerate(toc_entries):
        try:
            # Get the title
            title = entry.title.strip() if hasattr(entry, 'title') else f"Chapter {chapter_number}"
            
            # Get the href (file path)
            href = entry.href if hasattr(entry, 'href') else None
            if not href:
                continue
            
            # Extract the file name from href (remove anchor if present)
            file_name = href.split('#')[0]
            
            # Find the corresponding item in the book
            item = None
            for book_item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
                if book_item.file_name == file_name or book_item.file_name.endswith(file_name):
                    item = book_item
                    break
            
            if not item:
                continue
            
            # Parse the HTML content
            soup = BeautifulSoup(item.content, 'html.parser')
            
            # Remove unwanted tags
            for tag in soup(['script', 'style', 'nav', 'header', 'footer']):
                tag.decompose()
            
            # If there's an anchor in the href, try to extract content from that point
            anchor = None
            if '#' in href:
                anchor = href.split('#')[1]
            
            # Extract content, stopping where the next entry starts when it
            # is an anchor in this same file.
            stop_anchor = _next_anchor_in_file(toc_entries, entry_index, file_name)
            content = extract_content_from_soup(soup, anchor, stop_anchor)
            for extra in _continuation_items(spine_items, starts, entry_index):
                extra_soup = BeautifulSoup(extra.content, 'html.parser')
                for tag in extra_soup(['script', 'style', 'nav', 'header', 'footer']):
                    tag.decompose()
                content.extend(extract_content_from_soup(extra_soup))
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
        if item is not None and item.get_type() == ebooklib.ITEM_DOCUMENT:
            items.append(item)
    return items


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
        soup = BeautifulSoup(item.content, 'html.parser')
        for tag in soup(['script', 'style', 'nav', 'header', 'footer']):
            tag.decompose()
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


def _move_end_of_file_anchors(toc_entries: List, spine_items: List, spine_pos: Dict[str, int]) -> List:
    """Calibre splits sometimes leave a chapter's anchor on an empty marker at
    the END of the previous file. Such an entry really starts at the next spine
    file; return entries with that href corrected (others unchanged)."""
    from types import SimpleNamespace
    out = []
    soups: Dict[str, BeautifulSoup] = {}
    for e in toc_entries:
        href = getattr(e, 'href', None)
        new_href = href
        if href and '#' in href:
            name, _, anchor = href.partition('#')
            i = _spine_index(spine_pos, href)
            if i is not None and i + 1 < len(spine_items):
                item = spine_items[i]
                soup = soups.get(item.file_name)
                if soup is None:
                    soup = soups[item.file_name] = BeautifulSoup(item.content, 'html.parser')
                body = soup.find('body') or soup
                start = _within_body(_find_anchor(soup, anchor), body)
                if start is not None:
                    after = ''.join(extract_content_from_elements(_blocks_from(start, body)))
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


def _child_containing(container, element):
    """The direct child of `container` that is or contains `element`."""
    node = element
    while node is not None and node.parent is not container:
        node = node.parent
    return node


_BLOCK_NAMES = {'p', 'div', 'section', 'article', 'aside', 'blockquote',
                'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'table', 'ul', 'ol'}


def _blocks_from(start, body) -> List:
    """`start`'s block, then everything after it in document order."""
    node = start
    while (node.parent is not None and node.parent is not body
           and getattr(node, 'name', None) not in _BLOCK_NAMES):
        node = node.parent
    out = [node]
    cur = node
    while cur is not None and cur is not body:
        out.extend(cur.next_siblings)
        cur = cur.parent
    return [c for c in out if not (isinstance(c, NavigableString) and not str(c).strip())]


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
    soup = BeautifulSoup(spine_items[end].content, 'html.parser')
    for tag in soup(['script', 'style', 'nav', 'header', 'footer']):
        tag.decompose()
    return extract_content_before(soup, anchor)


def extract_content_before(soup: BeautifulSoup, stop_anchor: str) -> List[str]:
    """The blocks of a file before the one holding `stop_anchor`."""
    body = soup.find('body') or soup
    stop = _within_body(_find_anchor(soup, stop_anchor), body)
    if stop is None:
        return []
    container = body
    while True:
        kids = [c for c in container.children
                if not (isinstance(c, NavigableString) and not str(c).strip())]
        b = _child_containing(container, stop)
        if b is None or b not in kids:
            return []
        if kids.index(b) == 0 and b is not stop and hasattr(b, 'children'):
            container = b          # the anchor is inside the first block: look inside it
            continue
        return extract_content_from_elements(kids[:kids.index(b)])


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

def fallback_file_based_extraction(book) -> List[Dict]:
    """
    Fallback method to extract chapters when TOC is not available or empty.
    This uses the original file-based approach with improved title extraction.
    """
    chapters = []
    chapter_number = 1
    items = sorted(book.get_items_of_type(ebooklib.ITEM_DOCUMENT), key=lambda x: x.file_name)
    
    for item in items:
        # Skip obvious non-chapter files
        if any(p in item.file_name.lower() for p in ['cover', 'toc', 'nav', 'copyright', 'title']):
            continue
        
        soup = BeautifulSoup(item.content, 'html.parser')
        
        # Remove unwanted tags
        for tag in soup(['script', 'style', 'nav', 'header', 'footer']):
            tag.decompose()
        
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
    stop = _within_body(_find_anchor(soup, stop_anchor), body) if start is not None else None
    if start is not None and stop is None:
        # Last entry in the file: its own block and everything after it, at
        # every nesting level (not the wrapper around earlier entries).
        return extract_content_from_elements(_blocks_from(start, body))

    container = body
    from_top = False   # take the container from its first child
    if start is not None and stop is not None:
        # Descend while both anchors sit inside the same wrapper element.
        while True:
            a = _child_containing(container, start)
            b = _child_containing(container, stop)
            if a is start and a is b and stop is not start and hasattr(a, 'children'):
                # The start anchor wraps the next entry's anchor (a chapter
                # <div> ending in an "END OF THE FIRST STAGE" heading): the
                # chapter is start's own blocks up to that heading.
                container, from_top = a, True
                break
            if a is None or a is not b or a is start or a is stop or not hasattr(a, 'children'):
                break
            container = a

    children = [c for c in container.children
                if not (isinstance(c, NavigableString) and not str(c).strip())]
    if start is not None:
        first = None if from_top else _child_containing(container, start)
        if first is not None and first in children:
            children = children[children.index(first):]
        if stop is not None:
            last = _child_containing(container, stop)
            if last is not None and last in children:
                children = children[:children.index(last)]

    return extract_content_from_elements(children)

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


def extract_content_from_elements(elements) -> List[str]:
    """Extract formatted content from a list of elements/tags. Paragraphs are
    `Para` strings that record whether they are wholly italic."""
    content = []

    # Block tags that should trigger a new paragraph
    BLOCK_TAGS = {'p', 'div', 'section', 'article', 'aside', 'blockquote', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li'}

    def process_element(element):
        local_content = []
        current_buffer = []
        counts = [0, 0]   # letters, italic letters in the buffer

        def flush_buffer():
            if current_buffer:
                text = "".join(current_buffer).strip()
                if text:
                    local_content.append(_para(re.sub(r'\s+', ' ', text),
                                               counts[0] > 0 and counts[1] == counts[0]))
                current_buffer.clear()
            counts[0] = counts[1] = 0

        def add(node, text):
            current_buffer.append(text)
            total, ital = _letters(node)
            counts[0] += total
            counts[1] += ital

        # Handle direct children if it's a tag
        if hasattr(element, 'children'):
            for child in element.children:
                if isinstance(child, Comment):
                    continue
                if isinstance(child, NavigableString):
                    text = str(child).strip('\n\r')
                    if text:
                        add(child, text)
                elif isinstance(child, Tag):
                    if child.name == 'br':
                        flush_buffer()
                    elif child.name in BLOCK_TAGS:
                        flush_buffer()
                        local_content.extend(process_element(child))
                    else:
                        # Inline element (em, strong, span, etc.)
                        add(child, child.get_text())

            flush_buffer()
        return local_content

    for element in elements:
        if isinstance(element, Tag):
            content.extend(process_element(element))
        elif isinstance(element, NavigableString):
            text = str(element).strip()
            if text:
                total, ital = _letters(element)
                content.append(_para(re.sub(r'\s+', ' ', text), total > 0 and ital == total))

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
