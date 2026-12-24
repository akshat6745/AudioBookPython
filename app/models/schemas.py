from pydantic import BaseModel, Field
from typing import Annotated, List, Literal, Optional

# A chapter, page or paragraph number, or an age in hours. Further out no book
# has one, and past 64 bits the database refuses the number.
Number = Annotated[int, Field(ge=-1_000_000, le=1_000_000)]

class NovelInfo(BaseModel):
    id: Optional[str] = None
    slug: Optional[str] = None
    title: str
    author: Optional[str] = None
    chapterCount: Optional[int] = None
    source: str
    status: Optional[str] = None
    genres: Optional[List[str]] = None
    description: Optional[str] = None
    hasImages: Optional[bool] = False
    imageCount: Optional[int] = 0
    isPublic: Optional[bool] = False
    isOwner: Optional[bool] = False

class TTSRequest(BaseModel):
    text: str
    voice: str = "en-US-ChristopherNeural"
    
class TTSDualVoiceRequest(BaseModel):
    text: str
    paragraphVoice: str = "en-US-ChristopherNeural"
    dialogueVoice: str = "en-US-AriaNeural"

class UserLoginRequest(BaseModel):
    username: str
    password: str

class UserRegisterRequest(BaseModel):
    username: str
    password: str

class GoogleSignInRequest(BaseModel):
    idToken: str

class NovelProgress(BaseModel):
    novelName: str
    lastChapterRead: int

class UserProgressRequest(BaseModel):
    # No username field: the caller is identified by their access token.
    novelName: str
    lastChapterRead: Number
    # 0-based index into the chapter's `content` paragraphs (the chapter
    # title is NOT counted). Optional so older clients that only track the
    # chapter keep working: omitting it keeps the stored paragraph when the
    # chapter is unchanged and clears it when the chapter changes.
    paragraphIndex: Optional[Number] = Field(default=None, ge=0)

class SavedPassageRequest(BaseModel):
    # No username: the caller comes from the access token.
    novelName: str
    chapterNumber: Number = Field(ge=1)
    # Same convention as progress: 0-based into the chapter's `content`
    # paragraphs, chapter title not counted.
    paragraphIndex: Number = Field(ge=0)
    text: str = Field(min_length=1)

class FeedbackRequest(BaseModel):
    # No username: the caller comes from the access token.
    kind: Literal["bug", "idea", "other"] = "other"
    message: str = Field(min_length=1, max_length=2000)
    page: Optional[str] = Field(default=None, max_length=300)

class Chapter(BaseModel):
    number: int
    title: str
    content: List[str]

class Novel(BaseModel):
    title: str
    author: str
    chapters: List[Chapter]

class NovelUploadResponse(BaseModel):
    id: Optional[str] = None
    slug: Optional[str] = None
    title: str
    author: str
    chapterCount: int
    message: str = "Novel uploaded and parsed successfully"

class ImageInfo(BaseModel):
    id: str
    originalPath: str
    contentType: str
    size: int
    url: str

class NovelImagesResponse(BaseModel):
    novelId: str
    images: List[ImageInfo]
    count: int