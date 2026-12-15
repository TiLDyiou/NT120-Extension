export interface ExtractedComment {
  rootEl: HTMLElement;
  text: string;
  anchorEl: HTMLElement;
  blurEl: HTMLElement;
}

export interface SiteAdapter {
  id: 'youtube' | 'facebook';
  matches(url: URL): boolean;
  findCommentRoots(container: ParentNode): HTMLElement[];
  extractComment(rootEl: HTMLElement): ExtractedComment | null;
}
