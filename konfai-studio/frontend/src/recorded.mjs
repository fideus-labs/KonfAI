// SPDX-License-Identifier: Apache-2.0
// What the front and its recorder (demo/record.mjs) must read alike: the recorded demonstration finds nothing the
// day one of them reads a request, a question or a volume differently. Plain JavaScript, so Node runs the recorder.

/** A request as it is filed: its path and its sorted query. @param {URL} u */
export const requestKey = (u) => `${u.pathname}?${[...u.searchParams].map(([k, v]) => `${k}=${v}`).sort().join("&")}`;

/** A FidLab request's "- **Question**: ..." item, up to the next one: the item is match[0], its text match[1]. */
export const QUESTION = /\*\*Question\*\*:\s*([\s\S]+?)(?=\n- \*\*|\n\n|$)/;

/** A volume the viewer opens. */
export const VOLUME_FILE_RE = /\.(nii(\.gz)?|mha|mhd|nrrd)$/i;
